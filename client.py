# Client for the HE recommender. Encrypts a user's factor vector locally,
# sends it to the server for scoring over ciphertext, then decrypts the
# result and prints the top-10 recommendations. Accepts --user_id (default 196).
import argparse
import base64

import numpy as np
import requests
import tenseal as ts

import he_utils

N_ITEMS = 1682

parser = argparse.ArgumentParser(description="HE Recommender client")
parser.add_argument("--user_id", type=int, default=196)
args = parser.parse_args()

user_factors = np.load("models/user_factors.npy")
user_vec = user_factors[args.user_id - 1]

item_titles = {}
with open("data/ml-100k/u.item", encoding="latin-1") as f:
    for line in f:
        parts = line.strip().split("|")
        item_titles[int(parts[0])] = parts[1]

# Full context — client holds the secret key throughout
ctx = he_utils.create_ckks_context()

# Encrypt each factor dimension as an N_ITEMS-slot broadcast vector
enc_dims_bytes = he_utils.encrypt_for_scoring(ctx, user_vec, N_ITEMS)
enc_dims_b64 = [base64.b64encode(b).decode() for b in enc_dims_bytes]

# Public context (no secret key) for the server to bind deserialized ciphertexts
public_ctx_b64 = base64.b64encode(he_utils.serialize_public_context(ctx)).decode()

response = requests.post(
    "http://localhost:8000/recommend",
    json={"enc_dims": enc_dims_b64, "public_context": public_ctx_b64},
    timeout=120,
)
response.raise_for_status()
data = response.json()

# Client decrypts with its own secret key — server never held it
scores_enc = ts.ckks_vector_from(ctx, base64.b64decode(data["encrypted_scores"]))
scores = scores_enc.decrypt()

indexed = sorted(enumerate(scores[:N_ITEMS], start=1), key=lambda x: x[1], reverse=True)

print(f"\nUser {args.user_id} — Top 10 recommendations (computed over encrypted vector)")
print("-" * 60)
for rank, (item_id, score) in enumerate(indexed[:10], start=1):
    title = item_titles.get(item_id, f"item_{item_id}")
    print(f"  {rank:>2}. {title:<45}  score: {score:.4f}")
print("-" * 60)
print(f"Items scored       : {data['num_items_scored']}")
print(f"HE inference time  : {data['encrypted_inference_time_seconds']}s")
print("\nNote: the server computed all scores over ciphertext and never")
print("      saw the plaintext preference vector for user", args.user_id)
