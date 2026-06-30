# he-server — Node.js HE Sidecar

A small auxiliary server that runs the homomorphic dot-product over CKKS
ciphertexts produced by the browser. Pairs with the Angular frontend's
`SealService` so encryption and decryption happen entirely client-side.

Runs alongside the main FastAPI server:

| Process | Port | Responsibilities |
|---|---|---|
| FastAPI (`uvicorn server:app`) | 8000 | Catalog, configs, plaintext / DP / simulated-HE paths, `/item_factors` |
| **This service** | **8001** | Genuinely zero-knowledge: receives only ciphertexts + encryption params, returns encrypted scores |

## Install & run

```bash
cd he-server
npm install          # one-time
npm start            # starts on http://localhost:8001
```

The service expects FastAPI to be reachable on `http://localhost:8000`; it
fetches `item_factors` from there at startup. Override with the `FASTAPI_URL`
env var if needed.

## Endpoints

- `GET  /health` — readiness check, returns CKKS params and model shape
- `GET  /params` — the CKKS parameters the browser must mirror
- `POST /recommend_encrypted` — body: `{ encrypted_dims: string[] }`,
  returns `{ encrypted_scores, n_items, inference_ms }`

The server never decrypts and never receives the secret key. The watchlist
never reaches this process.

## Scripts

```bash
npm run verify             # one-process correctness check of the CKKS pipeline
npm start                  # run the sidecar on :8001
npm run benchmark          # encoding-strategy comparison (Broadcast vs Diagonal)
npm run benchmark:scaling  # scaling study (catalogue size + model dimensionality)
```

### Encoding-strategy benchmark

`npm run benchmark` runs the Chapter 5 experiment: it compares the **Broadcast**
encoding (the one the live system uses — 20 ciphertexts per query, no rotations)
against the **Diagonal** encoding (1 ciphertext per query plus one-time Galois
keys, with rotations server-side). It is standalone — it reads
`../models/item_factors.npy` directly, so neither FastAPI nor the sidecar needs
to be running.

It writes `../results/encoding_comparison.json` and `.md`. Render the figure with:

```bash
cd ..
python plot_encoding_comparison.py     # writes results/encoding_comparison.png
```

### Scaling benchmark

`npm run benchmark:scaling` runs the Sprint 3 study: how broadcast-encoding cost
scales with catalogue size (`n_items`, swept past the CKKS slot-count wall via
sharding) and with model dimensionality (`n_factors`). It is standalone and uses
synthetic models; if `../models/ml-1m/item_factors.npy` exists it also runs the
real MovieLens 1M model as an anchor point. Writes `../results/scaling.json`.
Render the two figures with:

```bash
cd ..
python plot_scaling.py     # writes results/scaling_n_items.png and scaling_n_factors.png
```
