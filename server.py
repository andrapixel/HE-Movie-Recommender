# FastAPI server for privacy-preserving recommendations.
# Endpoints:
#   GET  /health
#   GET  /movies              -> catalogue grouped by genre
#   GET  /configs             -> available experimental profiles (HE params, DP, plain)
#   POST /recommend           -> legacy: client supplies encrypted vector + public context
#   POST /recommend_watchlist -> new: server computes top-K from {config_id, watchlist}
#
# The /recommend_watchlist path is what the new Angular UI uses. It accepts a
# watchlist of item IDs and a profile-config ID, builds the query vector as the
# L2-normalised mean of the corresponding item factor rows, and runs the
# chosen privacy mode (CKKS-HE / differential privacy / plaintext).
#
# Note:
# When the UI uses the CKKS branches below, the *server* is the one doing the
# encryption, the homomorphic dot product, AND the decryption, because there is
# no in-browser CKKS yet. This is a SIMULATED round-trip useful for measuring
# server-side latency and demonstrating the pipeline. The genuinely
# client-side-encrypted path remains POST /recommend in client.py.
import base64
import time
from typing import List, Optional

import numpy as np
import tenseal as ts
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import he_utils

app = FastAPI(title="HE Recommender")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── globals populated on startup ─────────────────────────────────────────────
item_factors: np.ndarray = None
user_factors: np.ndarray = None
item_titles: dict[int, str] = {}
item_genres: dict[int, list[str]] = {}
movies_by_genre: dict[str, list[dict]] = {}

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children's", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

# ── experimental profiles ────────────────────────────────────────────────────
# Each login profile maps to one of these configs. The frontend renders these
# directly so users can see which technical setting they're demoing.
CONFIGS: dict[str, dict] = {
    "alice": {
        "id": "alice",
        "display_name": "Alice",
        "tagline": "Standard CKKS — the reference setup",
        "privacy_mode": "ckks",
        "poly_modulus_degree": 8192,
        "coeff_mod_bit_sizes": [60, 40, 40, 60],
        "scale_bits": 40,
        "dp_epsilon": None,
        "color": "#4f8ef7",
    },
    "bob": {
        "id": "bob",
        "display_name": "Bob",
        "tagline": "Fast CKKS — smaller ring, larger error",
        "privacy_mode": "ckks",
        "poly_modulus_degree": 4096,
        "coeff_mod_bit_sizes": [40, 20, 40],
        "scale_bits": 20,
        "dp_epsilon": None,
        "color": "#f7c14f",
    },
    "carol": {
        "id": "carol",
        "display_name": "Carol",
        "tagline": "Heavy CKKS — slower but tighter precision",
        "privacy_mode": "ckks",
        "poly_modulus_degree": 16384,
        "coeff_mod_bit_sizes": [60, 40, 40, 40, 60],
        "scale_bits": 40,
        "dp_epsilon": None,
        "color": "#a06bff",
    },
    "dave": {
        "id": "dave",
        "display_name": "Dave",
        "tagline": "Plain — no privacy, baseline for comparison",
        "privacy_mode": "plain",
        "poly_modulus_degree": None,
        "coeff_mod_bit_sizes": None,
        "scale_bits": None,
        "dp_epsilon": None,
        "color": "#9ca3af",
    },
    "eve": {
        "id": "eve",
        "display_name": "Eve",
        "tagline": "Differential privacy — Laplace noise on user vec",
        "privacy_mode": "dp",
        "poly_modulus_degree": None,
        "coeff_mod_bit_sizes": None,
        "scale_bits": None,
        "dp_epsilon": 1.0,
        "color": "#4ade80",
    },
    "faythe": {
        # Faythe is the *honest* profile: encryption and decryption happen in
        # the browser via node-seal, and her queries are routed to the Node
        # sidecar on :8001. The server proper never sees plaintext.
        "id": "faythe",
        "display_name": "Faythe",
        "tagline": "Real browser-side CKKS — zero-knowledge inference",
        "privacy_mode": "ckks_client",
        "poly_modulus_degree": 8192,
        "coeff_mod_bit_sizes": [60, 40, 40, 60],
        "scale_bits": 40,
        "dp_epsilon": None,
        "color": "#ec4899",
    },
}


@app.on_event("startup")
async def startup() -> None:
    global item_factors, user_factors, item_titles, item_genres, movies_by_genre

    item_factors = np.load("models/item_factors.npy")
    user_factors = np.load("models/user_factors.npy")

    # Parse u.item: id | title | date | video_release | url | 19 binary genre flags
    movies: list[dict] = []
    with open("data/ml-100k/u.item", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) < 5 + 19:
                continue
            item_id = int(parts[0])
            title = parts[1]
            flags = [int(x) for x in parts[5:5 + 19]]
            genres = [GENRES[i] for i, v in enumerate(flags) if v == 1 and GENRES[i] != "unknown"]
            item_titles[item_id] = title
            item_genres[item_id] = genres
            movies.append({"id": item_id, "title": title, "genres": genres})

    # Group movies by genre (a movie appears under every genre it carries)
    movies_by_genre = {g: [] for g in GENRES if g != "unknown"}
    for m in movies:
        for g in m["genres"]:
            if g in movies_by_genre:
                movies_by_genre[g].append(m)

    # Cap each genre at 30 movies for UI sanity, sorted by item_id (~popularity proxy)
    for g in movies_by_genre:
        movies_by_genre[g] = sorted(movies_by_genre[g], key=lambda m: m["id"])[:30]

    print(
        f"Loaded {item_factors.shape[0]} items, "
        f"{user_factors.shape[0]} users, {len(item_titles)} titles, "
        f"{sum(len(v) for v in movies_by_genre.values())} movie-tile slots across "
        f"{len(movies_by_genre)} genres"
    )


# ── request models ───────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    enc_dims: List[str]
    public_context: str


class WatchlistRecommendRequest(BaseModel):
    config_id: str
    watchlist: List[int]                 # item IDs the user has added
    seed_user_id: Optional[int] = None   # optional warm start when watchlist is empty
    top_k: int = 10


# ── helpers ──────────────────────────────────────────────────────────────────
def _build_query_vector(watchlist: list[int], seed_user_id: Optional[int]) -> np.ndarray:
    """Compute the user query vector as the L2-normalised mean of watched-item factors.
    If the watchlist is empty, fall back to the pre-trained vector for `seed_user_id`
    (or to the population mean if no seed was supplied)."""
    n_dims = item_factors.shape[1]
    if watchlist:
        rows = [item_factors[i - 1] for i in watchlist
                if 1 <= i <= item_factors.shape[0]]
        if rows:
            v = np.mean(np.stack(rows, axis=0), axis=0)
        else:
            v = np.zeros(n_dims)
    elif seed_user_id is not None and 1 <= seed_user_id <= user_factors.shape[0]:
        v = user_factors[seed_user_id - 1].copy()
    else:
        v = np.mean(item_factors, axis=0)

    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def _ckks_context(cfg: dict) -> ts.Context:
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=cfg["poly_modulus_degree"],
        coeff_mod_bit_sizes=cfg["coeff_mod_bit_sizes"],
    )
    ctx.global_scale = 2 ** cfg["scale_bits"]
    ctx.generate_galois_keys()
    ctx.generate_relin_keys()
    return ctx


def _score_ckks(user_vec: np.ndarray, cfg: dict) -> tuple[np.ndarray, float, float]:
    n_items = item_factors.shape[0]
    ctx = _ckks_context(cfg)

    t0 = time.perf_counter()
    enc_dims_bytes = he_utils.encrypt_for_scoring(ctx, user_vec, n_items)
    encrypt_time = time.perf_counter() - t0

    t0 = time.perf_counter()
    scores_bytes = he_utils.compute_batched_scores(ctx, enc_dims_bytes, item_factors)
    inference_time = time.perf_counter() - t0

    scores = np.array(ts.ckks_vector_from(ctx, scores_bytes).decrypt()[:n_items])
    return scores, encrypt_time, inference_time


def _score_plain(user_vec: np.ndarray) -> tuple[np.ndarray, float, float]:
    t0 = time.perf_counter()
    scores = item_factors @ user_vec
    inf = time.perf_counter() - t0
    return scores, 0.0, inf


def _score_dp(user_vec: np.ndarray, cfg: dict) -> tuple[np.ndarray, float, float]:
    """Add Laplace noise calibrated to L1 sensitivity (factors are L2-normalised
    so we use sqrt(d) as a loose L1 bound -- this is the standard DP-MF recipe
    used in Friedman & Schuster 2010 and McSherry & Mironov 2009)."""
    epsilon = cfg["dp_epsilon"] or 1.0
    sensitivity = float(np.sqrt(user_vec.shape[0]))
    noise = np.random.laplace(0.0, sensitivity / epsilon, size=user_vec.shape)
    noisy_vec = user_vec + noise
    norm = np.linalg.norm(noisy_vec)
    if norm > 0:
        noisy_vec = noisy_vec / norm

    t0 = time.perf_counter()
    scores = item_factors @ noisy_vec
    inf = time.perf_counter() - t0
    return scores, 0.0, inf


# ── endpoints ────────────────────────────────────────────────────────────────
@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/configs")
async def configs():
    """The experimental profiles the login screen exposes."""
    return {"configs": list(CONFIGS.values())}


@app.get("/movies")
async def movies():
    """Movies grouped by genre, ready for the browse view."""
    if not movies_by_genre:
        raise HTTPException(status_code=503, detail="Catalogue not loaded")
    return {"genres": list(movies_by_genre.keys()), "movies_by_genre": movies_by_genre}


@app.get("/catalog")
async def catalog():
    """Full id -> {title, genres} map for every item.
    The browser needs this to label recommendations: the HE path ranks all
    1,682 items, but /movies is genre-capped and would leave many item IDs
    without a title. Titles and genres are public metadata."""
    if not item_titles:
        raise HTTPException(status_code=503, detail="Catalogue not loaded")
    return {
        "items": [
            {
                "id": iid,
                "title": item_titles[iid],
                "genres": item_genres.get(iid, []),
            }
            for iid in sorted(item_titles)
        ]
    }


@app.get("/item_factors")
async def get_item_factors():
    """Public trained model.
    Returned plaintext on purpose: the browser uses it to build its query
    vector locally (so the watchlist never leaves the client), and the Node
    HE sidecar uses it as the plaintext multiplicand in the homomorphic dot
    product. The factors carry no per-user information."""
    if item_factors is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
    return {
        "shape": list(item_factors.shape),
        "data": item_factors.astype(float).tolist(),
    }


@app.post("/recommend_watchlist")
async def recommend_watchlist(req: WatchlistRecommendRequest):
    if item_factors is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")

    cfg = CONFIGS.get(req.config_id)
    if cfg is None:
        raise HTTPException(
            status_code=400,
            detail=f"unknown config_id '{req.config_id}'. Known: {list(CONFIGS)}",
        )

    if cfg["privacy_mode"] == "ckks_client":
        raise HTTPException(
            status_code=400,
            detail=(
                "config 'faythe' is zero-knowledge — its queries go to the "
                "Node HE sidecar on :8001, not this endpoint"
            ),
        )

    user_vec = _build_query_vector(req.watchlist, req.seed_user_id)

    if cfg["privacy_mode"] == "ckks":
        scores, enc_t, inf_t = _score_ckks(user_vec, cfg)
    elif cfg["privacy_mode"] == "dp":
        scores, enc_t, inf_t = _score_dp(user_vec, cfg)
    else:
        scores, enc_t, inf_t = _score_plain(user_vec)

    # Exclude items already on the watchlist from the top-K
    watch_set = set(req.watchlist)
    ranked = [int(i) for i in np.argsort(scores)[::-1] if (i + 1) not in watch_set]
    top = ranked[: req.top_k]

    recommendations = [
        {
            "rank": rank + 1,
            "item_id": int(idx + 1),
            "title": item_titles.get(int(idx + 1), f"item_{int(idx + 1)}"),
            "genres": item_genres.get(int(idx + 1), []),
            "score": float(scores[idx]),
        }
        for rank, idx in enumerate(top)
    ]

    return {
        "config": {
            "id": cfg["id"],
            "display_name": cfg["display_name"],
            "privacy_mode": cfg["privacy_mode"],
        },
        "recommendations": recommendations,
        "metrics": {
            "encrypt_seconds": round(enc_t, 4),
            "inference_seconds": round(inf_t, 4),
            "total_seconds": round(enc_t + inf_t, 4),
            "items_scored": int(item_factors.shape[0]),
            "watchlist_size": len(req.watchlist),
        },
    }


# ── legacy endpoints kept for client.py / evaluate.py ────────────────────────
@app.post("/recommend")
async def recommend(request: Request, user_id: int | None = None):
    if user_id is not None:
        if user_factors is None:
            raise HTTPException(status_code=503, detail="Model not loaded yet")
        if user_id < 1 or user_id > user_factors.shape[0]:
            raise HTTPException(
                status_code=400,
                detail=f"user_id must be between 1 and {user_factors.shape[0]}",
            )

        n_items = item_factors.shape[0]
        user_vec = user_factors[user_id - 1]
        ctx = he_utils.create_ckks_context()

        enc_dims_bytes = he_utils.encrypt_for_scoring(ctx, user_vec, n_items)

        t0 = time.perf_counter()
        scores_bytes = he_utils.compute_batched_scores(ctx, enc_dims_bytes, item_factors)
        inference_time = time.perf_counter() - t0

        scores = np.array(ts.ckks_vector_from(ctx, scores_bytes).decrypt()[:n_items])
        ranked = np.argsort(scores)[::-1][:10]
        recommendations = [
            {
                "rank": int(rank + 1),
                "item_id": int(idx + 1),
                "title": item_titles.get(int(idx + 1), f"item_{int(idx + 1)}"),
                "score": float(scores[idx]),
            }
            for rank, idx in enumerate(ranked)
        ]
        return {
            "recommendations": recommendations,
            "num_items_scored": n_items,
            "encrypted_inference_time_seconds": round(inference_time, 4),
        }

    try:
        body = await request.json()
        req = RecommendRequest(**body)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid request body: {e}")

    try:
        ctx = ts.context_from(base64.b64decode(req.public_context))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to deserialize context: {e}")

    enc_dims_bytes = [base64.b64decode(s) for s in req.enc_dims]

    t0 = time.perf_counter()
    scores_bytes = he_utils.compute_batched_scores(ctx, enc_dims_bytes, item_factors)
    inference_time = time.perf_counter() - t0

    return {
        "encrypted_scores": base64.b64encode(scores_bytes).decode(),
        "num_items_scored": item_factors.shape[0],
        "encrypted_inference_time_seconds": round(inference_time, 4),
    }
