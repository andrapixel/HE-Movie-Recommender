# TenSEAL/CKKS helpers: context creation, encryption, decryption, and the
# batched SIMD scoring path used by both server.py and evaluate.py.
# Run as __main__ for a self-test of all three operations.
import tenseal as ts
import numpy as np


def create_ckks_context() -> ts.Context:
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2**40
    context.generate_galois_keys()
    context.generate_relin_keys()
    return context


def serialize_public_context(context: ts.Context) -> bytes:
    public_ctx = context.copy()
    public_ctx.make_context_public()
    return public_ctx.serialize()


def encrypt_vector(context: ts.Context, vector: np.ndarray) -> ts.CKKSVector:
    return ts.ckks_vector(context, vector.astype(float).tolist())


def decrypt_vector(encrypted_vec: ts.CKKSVector) -> np.ndarray:
    return np.array(encrypted_vec.decrypt())


def encrypt_for_scoring(context: ts.Context, user_vec: np.ndarray, n_items: int) -> list[bytes]:
    """Encrypt each component of user_vec as an n_items-slot broadcast vector.
    Returns one serialized CKKSVector per dimension."""
    return [
        ts.ckks_vector(context, [float(u)] * n_items).serialize()
        for u in user_vec
    ]


def compute_batched_scores(
    context: ts.Context,
    enc_dims_bytes: list[bytes],
    item_factors: np.ndarray,
) -> bytes:
    """Accumulate encrypted SIMD dot products for all items without decrypting.
    enc_dims_bytes: one serialized broadcast CKKSVector per user-factor dimension.
    item_factors: (n_items, n_dims) plaintext matrix.
    Returns a serialized CKKSVector of n_items encrypted scores."""
    scores_enc = None
    for j, enc_bytes in enumerate(enc_dims_bytes):
        enc_j = ts.ckks_vector_from(context, enc_bytes)
        product = enc_j * item_factors[:, j].astype(float).tolist()
        scores_enc = product if j == 0 else scores_enc + product
    return scores_enc.serialize()


def encrypted_dot_product(
    encrypted_vec: ts.CKKSVector, plaintext_matrix: np.ndarray
) -> list[float]:
    scores = []
    for row in plaintext_matrix:
        dot = encrypted_vec.dot(row.astype(float).tolist())
        scores.append(dot.decrypt()[0])
    return scores


if __name__ == "__main__":
    ctx = create_ckks_context()

    # --- encrypt/decrypt round-trip ---
    vec = np.random.rand(20)
    enc = encrypt_vector(ctx, vec)
    dec = decrypt_vector(enc)
    print(f"Encrypt/decrypt max abs error : {np.max(np.abs(vec - dec)):.2e}")

    # --- encrypted dot product vs numpy (sequential, used in self-test only) ---
    mat = np.random.rand(5, 20)
    enc_scores = encrypted_dot_product(enc, mat)
    plain_scores = mat @ vec
    print(f"Dot product max abs error     : {np.max(np.abs(plain_scores - enc_scores)):.2e}")

    # --- batched SIMD scoring (server path) ---
    n_items = 10
    mat2 = np.random.rand(n_items, 20)
    enc_dims_bytes = encrypt_for_scoring(ctx, vec, n_items)
    scores_bytes = compute_batched_scores(ctx, enc_dims_bytes, mat2)
    scores_dec = np.array(ts.ckks_vector_from(ctx, scores_bytes).decrypt()[:n_items])
    plain_batched = mat2 @ vec
    print(f"Batched scoring max abs error : {np.max(np.abs(plain_batched - scores_dec)):.2e}")
