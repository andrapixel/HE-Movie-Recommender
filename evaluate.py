# Evaluation suite for the HE recommender. Runs three experiments:
#   1. Accuracy  — HE vs plaintext top-10 overlap across 20 sampled users
#   2. Latency   — 10 repeated HE inferences for user 196
#   3. Sensitivity — CKKS parameter sweep (N=4096/8192/16384)
# Requires the server to be running at localhost:8000. Saves figures to results/.
import base64
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
import tenseal as ts

import he_utils

RESULTS_DIR = "results"
N_ITEMS = 1682
N_USERS = 943
SERVER_URL = "http://localhost:8000"

os.makedirs(RESULTS_DIR, exist_ok=True)

user_factors = np.load("models/user_factors.npy")
item_factors = np.load("models/item_factors.npy")

item_titles: dict[int, str] = {}
with open("data/ml-100k/u.item", encoding="latin-1") as f:
    for line in f:
        parts = line.strip().split("|")
        item_titles[int(parts[0])] = parts[1]

# ── helpers ───────────────────────────────────────────────────────────────────

def plaintext_top_k(user_vec: np.ndarray, k: int = 10) -> set[int]:
    scores = item_factors @ user_vec
    return set((np.argsort(scores)[::-1][:k] + 1).tolist())  # 1-based


def he_recommend(user_vec: np.ndarray, ctx: ts.Context) -> tuple[set[int], float]:
    enc_dims_bytes = he_utils.encrypt_for_scoring(ctx, user_vec, N_ITEMS)
    enc_dims_b64 = [base64.b64encode(b).decode() for b in enc_dims_bytes]
    public_ctx_b64 = base64.b64encode(he_utils.serialize_public_context(ctx)).decode()

    resp = requests.post(
        f"{SERVER_URL}/recommend",
        json={"enc_dims": enc_dims_b64, "public_context": public_ctx_b64},
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()

    scores_enc = ts.ckks_vector_from(ctx, base64.b64decode(data["encrypted_scores"]))
    scores = scores_enc.decrypt()
    indexed = sorted(enumerate(scores[:N_ITEMS], start=1), key=lambda x: x[1], reverse=True)
    top_k_ids = set(item_id for item_id, _ in indexed[:10])
    return top_k_ids, data["encrypted_inference_time_seconds"]


# ── Experiment 1 — Accuracy ───────────────────────────────────────────────────

print("\n" + "=" * 62)
print("Experiment 1 — Accuracy: HE vs plaintext top-10 overlap")
print("=" * 62)

random.seed(42)
sample_user_ids = random.sample(range(1, N_USERS + 1), 20)
ctx_shared = he_utils.create_ckks_context()
overlap_pcts: list[float] = []

print(f"\n  {'User':>5}  {'Plain top-3':>26}  {'HE top-3':>26}  {'Match':>6}")
print("  " + "-" * 70)

for uid in sample_user_ids:
    user_vec = user_factors[uid - 1]
    plain_topk = plaintext_top_k(user_vec)
    he_topk, _ = he_recommend(user_vec, ctx_shared)
    pct = 100.0 * len(plain_topk & he_topk) / 10
    overlap_pcts.append(pct)

    plain_preview = ", ".join(str(i) for i in sorted(plain_topk)[:3])
    he_preview = ", ".join(str(i) for i in sorted(he_topk)[:3])
    print(f"  {uid:>5}  {plain_preview:>26}  {he_preview:>26}  {pct:>5.0f}%")

mean_overlap = float(np.mean(overlap_pcts))
print(f"\n  Mean overlap across 20 users: {mean_overlap:.1f}%")

fig, ax = plt.subplots(figsize=(12, 4))
colors = ["#4C72B0" if p == 100 else "#DD8452" for p in overlap_pcts]
ax.bar(range(20), overlap_pcts, color=colors)
ax.axhline(mean_overlap, color="red", linestyle="--", linewidth=1.5,
           label=f"Mean = {mean_overlap:.1f}%")
ax.set_xticks(range(20))
ax.set_xticklabels([str(u) for u in sample_user_ids], rotation=45, ha="right", fontsize=8)
ax.set_xlabel("User ID")
ax.set_ylabel("Top-10 overlap (%)")
ax.set_ylim(0, 115)
ax.set_title("Experiment 1 — HE vs Plaintext Recommendation Accuracy")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "accuracy.png"), dpi=150)
plt.close()
print(f"  Saved results/accuracy.png")


# ── Experiment 2 — Latency ────────────────────────────────────────────────────

print("\n" + "=" * 62)
print("Experiment 2 — Latency: 10 runs, user 196")
print("=" * 62)

user_vec_196 = user_factors[196 - 1]
ctx_lat = he_utils.create_ckks_context()
latencies: list[float] = []

print(f"\n  {'Run':>4}  {'Server inference (s)':>22}")
print("  " + "-" * 30)

for i in range(10):
    _, inf_time = he_recommend(user_vec_196, ctx_lat)
    latencies.append(inf_time)
    print(f"  {i + 1:>4}  {inf_time:>22.4f}")

print(f"\n  Mean : {np.mean(latencies):.4f}s")
print(f"  Min  : {np.min(latencies):.4f}s")
print(f"  Max  : {np.max(latencies):.4f}s")
print(f"  Std  : {np.std(latencies):.4f}s")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(range(1, 11), latencies, marker="o", color="#4C72B0", linewidth=2, markersize=6)
ax.axhline(np.mean(latencies), color="red", linestyle="--", linewidth=1.5,
           label=f"Mean = {np.mean(latencies):.4f}s")
ax.fill_between(range(1, 11),
                [np.mean(latencies) - np.std(latencies)] * 10,
                [np.mean(latencies) + np.std(latencies)] * 10,
                alpha=0.15, color="red", label="±1 std")
ax.set_xlabel("Run")
ax.set_ylabel("Inference time (s)")
ax.set_title("Experiment 2 — HE Inference Latency (10 runs, user 196)")
ax.set_xticks(range(1, 11))
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "latency.png"), dpi=150)
plt.close()
print(f"  Saved results/latency.png")


# ── Experiment 3 — CKKS parameter sensitivity ────────────────────────────────

print("\n" + "=" * 62)
print("Experiment 3 — CKKS parameter sensitivity (local, user 196)")
print("=" * 62)

PARAM_CONFIGS = [
    {"poly_modulus_degree": 4096,  "coeff_mod_bit_sizes": [40, 20, 40],         "scale_bits": 20},
    {"poly_modulus_degree": 8192,  "coeff_mod_bit_sizes": [60, 40, 40, 60],     "scale_bits": 40},
    {"poly_modulus_degree": 16384, "coeff_mod_bit_sizes": [60, 40, 40, 40, 60], "scale_bits": 40},
]

user_vec_test = user_factors[196 - 1]
plain_scores_ref = item_factors @ user_vec_test

param_labels: list[str] = []
enc_times:    list[float] = []
inf_times:    list[float] = []
errors:       list[float] = []

print(f"\n  {'N':>6}  {'Scale':>7}  {'Enc (s)':>9}  {'Inf (s)':>9}  {'Max error':>12}")
print("  " + "-" * 52)

for cfg in PARAM_CONFIGS:
    N        = cfg["poly_modulus_degree"]
    bits     = cfg["coeff_mod_bit_sizes"]
    sbits    = cfg["scale_bits"]
    label    = f"N={N}"

    try:
        ctx = ts.context(ts.SCHEME_TYPE.CKKS, N, coeff_mod_bit_sizes=bits)
        ctx.global_scale = 2 ** sbits
        ctx.generate_galois_keys()
        ctx.generate_relin_keys()

        t0 = time.perf_counter()
        enc_dims_bytes = [
            ts.ckks_vector(ctx, [float(u)] * N_ITEMS).serialize()
            for u in user_vec_test
        ]
        enc_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        scores_bytes = he_utils.compute_batched_scores(ctx, enc_dims_bytes, item_factors)
        inf_time = time.perf_counter() - t0

        he_scores = np.array(
            ts.ckks_vector_from(ctx, scores_bytes).decrypt()[:N_ITEMS]
        )
        max_err = float(np.max(np.abs(plain_scores_ref - he_scores)))

        param_labels.append(label)
        enc_times.append(enc_time)
        inf_times.append(inf_time)
        errors.append(max_err)

        print(f"  {N:>6}  2^{sbits:<4}  {enc_time:>9.3f}  {inf_time:>9.3f}  {max_err:>12.2e}")

    except Exception as exc:
        print(f"  {N:>6}  FAILED: {exc}")
        param_labels.append(label)
        enc_times.append(float("nan"))
        inf_times.append(float("nan"))
        errors.append(float("nan"))

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
bar_color = "#4C72B0"
x = np.arange(len(param_labels))
w = 0.5

axes[0].bar(x, enc_times, w, color=bar_color)
axes[0].set_title("Encryption time (s)")
axes[0].set_xticks(x); axes[0].set_xticklabels(param_labels)
axes[0].set_ylabel("Seconds")

axes[1].bar(x, inf_times, w, color="#DD8452")
axes[1].set_title("Inference time (s)")
axes[1].set_xticks(x); axes[1].set_xticklabels(param_labels)

axes[2].bar(x, errors, w, color="#55A868")
axes[2].set_title("Max decrypt error")
axes[2].set_xticks(x); axes[2].set_xticklabels(param_labels)
valid_errors = [e for e in errors if not np.isnan(e) and e > 0]
if valid_errors:
    axes[2].set_yscale("log")

plt.suptitle("Experiment 3 — CKKS Parameter Sensitivity", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "parameters.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"\n  Saved results/parameters.png")


# ── Experiment 4 — Top-10 quality vs MovieLens ua.test ───────────────────────

print("\n" + "=" * 62)
print("Experiment 4 — Top-10 quality: Precision@10 and NDCG@10")
print("           against MovieLens ua.test (10 held-out ratings/user)")
print("=" * 62)

K = 10
RELEVANCE_THRESHOLD = 4  # ratings >= 4 count as relevant ground truth


def parse_ratings(path: str) -> dict[int, list[tuple[int, int]]]:
    """Return {user_id: [(item_id, rating), ...]} from a tab-separated MovieLens file."""
    by_user: dict[int, list[tuple[int, int]]] = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 3:
                continue
            uid, iid, rating = int(parts[0]), int(parts[1]), int(parts[2])
            by_user.setdefault(uid, []).append((iid, rating))
    return by_user


ua_base = parse_ratings("data/ml-100k/ua.base")
ua_test = parse_ratings("data/ml-100k/ua.test")

seen_items: dict[int, set[int]] = {
    uid: {iid for iid, _ in ratings} for uid, ratings in ua_base.items()
}
relevant_items: dict[int, set[int]] = {
    uid: {iid for iid, r in ratings if r >= RELEVANCE_THRESHOLD}
    for uid, ratings in ua_test.items()
}


def topk_excluding(scores: np.ndarray, seen: set[int], k: int = K) -> list[int]:
    """Return the k highest-scoring item IDs (1-based) that aren't in `seen`."""
    ranked = (np.argsort(scores)[::-1] + 1).tolist()  # 1-based descending
    picked: list[int] = []
    for item_id in ranked:
        if item_id not in seen:
            picked.append(int(item_id))
            if len(picked) == k:
                break
    return picked


def precision_at_k(rec: list[int], relevant: set[int], k: int = K) -> float:
    return sum(1 for r in rec[:k] if r in relevant) / k


def ndcg_at_k(rec: list[int], relevant: set[int], k: int = K) -> float:
    dcg = sum(1.0 / np.log2(i + 2) for i, r in enumerate(rec[:k]) if r in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_hits))
    return dcg / idcg if idcg > 0 else 0.0


# Sample 20 users that actually have relevant items in ua.test
random.seed(123)
eligible_users = [uid for uid in range(1, N_USERS + 1) if relevant_items.get(uid)]
sample_q = sorted(random.sample(eligible_users, min(20, len(eligible_users))))

ctx_q = he_utils.create_ckks_context()
plain_p10: list[float] = []
he_p10:    list[float] = []
plain_ndcg: list[float] = []
he_ndcg:    list[float] = []

print(f"\n  {'User':>5}  {'#rel':>5}  {'P@10 plain':>11}  {'P@10 HE':>9}  {'NDCG plain':>11}  {'NDCG HE':>9}")
print("  " + "-" * 66)

for uid in sample_q:
    user_vec = user_factors[uid - 1]
    seen = seen_items.get(uid, set())
    rel = relevant_items[uid]

    plain_scores = item_factors @ user_vec
    plain_top = topk_excluding(plain_scores, seen, K)

    enc_dims_bytes = he_utils.encrypt_for_scoring(ctx_q, user_vec, N_ITEMS)
    enc_dims_b64 = [base64.b64encode(b).decode() for b in enc_dims_bytes]
    public_ctx_b64 = base64.b64encode(he_utils.serialize_public_context(ctx_q)).decode()
    resp = requests.post(
        f"{SERVER_URL}/recommend",
        json={"enc_dims": enc_dims_b64, "public_context": public_ctx_b64},
        timeout=120,
    )
    resp.raise_for_status()
    he_scores = np.array(
        ts.ckks_vector_from(
            ctx_q, base64.b64decode(resp.json()["encrypted_scores"])
        ).decrypt()[:N_ITEMS]
    )
    he_top = topk_excluding(he_scores, seen, K)

    p_plain = precision_at_k(plain_top, rel, K)
    p_he    = precision_at_k(he_top,    rel, K)
    n_plain = ndcg_at_k(plain_top, rel, K)
    n_he    = ndcg_at_k(he_top,    rel, K)

    plain_p10.append(p_plain);   he_p10.append(p_he)
    plain_ndcg.append(n_plain);  he_ndcg.append(n_he)

    print(f"  {uid:>5}  {len(rel):>5}  {p_plain:>11.3f}  {p_he:>9.3f}  {n_plain:>11.3f}  {n_he:>9.3f}")

print(f"\n  Mean Precision@10 — plaintext: {np.mean(plain_p10):.4f}   HE: {np.mean(he_p10):.4f}")
print(f"  Mean NDCG@10      — plaintext: {np.mean(plain_ndcg):.4f}   HE: {np.mean(he_ndcg):.4f}")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
x = np.arange(len(sample_q))
w = 0.4

axes[0].bar(x - w / 2, plain_p10, w, label="Plaintext", color="#4C72B0")
axes[0].bar(x + w / 2, he_p10,    w, label="HE",        color="#DD8452")
axes[0].axhline(np.mean(plain_p10), color="#4C72B0", linestyle=":", linewidth=1,
                label=f"Plain mean = {np.mean(plain_p10):.3f}")
axes[0].axhline(np.mean(he_p10),    color="#DD8452", linestyle=":", linewidth=1,
                label=f"HE mean = {np.mean(he_p10):.3f}")
axes[0].set_title("Precision@10 per user")
axes[0].set_xlabel("User ID"); axes[0].set_ylabel("Precision@10")
axes[0].set_xticks(x)
axes[0].set_xticklabels([str(u) for u in sample_q], rotation=45, ha="right", fontsize=8)
axes[0].set_ylim(0, 1.05)
axes[0].legend(fontsize=8)

axes[1].bar(x - w / 2, plain_ndcg, w, label="Plaintext", color="#4C72B0")
axes[1].bar(x + w / 2, he_ndcg,    w, label="HE",        color="#DD8452")
axes[1].axhline(np.mean(plain_ndcg), color="#4C72B0", linestyle=":", linewidth=1,
                label=f"Plain mean = {np.mean(plain_ndcg):.3f}")
axes[1].axhline(np.mean(he_ndcg),    color="#DD8452", linestyle=":", linewidth=1,
                label=f"HE mean = {np.mean(he_ndcg):.3f}")
axes[1].set_title("NDCG@10 per user")
axes[1].set_xlabel("User ID"); axes[1].set_ylabel("NDCG@10")
axes[1].set_xticks(x)
axes[1].set_xticklabels([str(u) for u in sample_q], rotation=45, ha="right", fontsize=8)
axes[1].set_ylim(0, 1.05)
axes[1].legend(fontsize=8)

plt.suptitle(
    f"Experiment 4 — Top-10 Quality vs ua.test (relevance: rating ≥ {RELEVANCE_THRESHOLD})",
    y=1.02,
)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "topk_quality.png"), dpi=150, bbox_inches="tight")
plt.close()
print(f"  Saved results/topk_quality.png")


print("\n" + "=" * 62)
print("All experiments complete. Figures in results/")
print("=" * 62)
