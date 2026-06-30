/*
 * he-server — Node.js sidecar for genuinely zero-knowledge CKKS recommendation.
 *
 * Architecture:
 *   - Browser holds the CKKS secret key.
 *   - Browser computes user vector = mean(item_factors[i] for i in watchlist)
 *     locally (item_factors are the public trained model, fetched once).
 *   - Browser encrypts each of the n_factors components as a broadcast
 *     ciphertext (n_items slots, each holding the scalar component) and POSTs
 *     them here along with the public encryption parameters.
 *   - THIS server runs the homomorphic dot product over plaintext item_factors
 *     and returns the encrypted scores. It never sees plaintext user data and
 *     it never holds the secret key.
 *
 * Endpoints:
 *   GET  /health
 *   GET  /params            — server-side CKKS parameter recommendation
 *   POST /recommend_encrypted
 *
 * The plaintext model is fetched from FastAPI on :8000 at startup so there is
 * a single source of truth (train.py -> item_factors.npy -> FastAPI -> here).
 */

const express = require("express");
const cors = require("cors");
const SEAL = require("node-seal");

const PORT = parseInt(process.env.HE_PORT || "8001", 10);
const FASTAPI_URL = process.env.FASTAPI_URL || "http://localhost:8000";

// CKKS parameters. Must match what the browser uses (Faythe's profile).
const POLY_MODULUS_DEGREE = 8192;
const COEFF_MOD_BIT_SIZES = [60, 40, 40, 60];
const SCALE_BITS = 40;

let seal;                  // node-seal namespace (after WASM init)
let context;               // SEAL Context
let encoder;               // CKKSEncoder
let evaluator;             // Evaluator
let scale;                 // global scale = 2 ** SCALE_BITS
let itemFactors = null;    // (n_items × n_factors) plaintext model
let nItems = 0;
let nFactors = 0;
let itemFactorCols = [];   // pre-encoded columns for efficiency

// ── helpers ─────────────────────────────────────────────────────────────────

async function fetchItemFactors() {
  const url = `${FASTAPI_URL}/item_factors`;
  console.log(`[he-server] fetching item_factors from ${url} …`);
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`/item_factors fetch failed: ${resp.status} ${resp.statusText}`);
  }
  const body = await resp.json();
  if (!body || !body.shape || !body.data) {
    throw new Error("/item_factors returned malformed payload");
  }
  const [rows, cols] = body.shape;
  itemFactors = body.data;        // 2-D array, rows = items, cols = factors
  nItems = rows;
  nFactors = cols;
  console.log(`[he-server] model loaded: ${rows} items × ${cols} factors`);
}

function setupSEAL() {
  const params = seal.EncryptionParameters(seal.SchemeType.ckks);
  params.setPolyModulusDegree(POLY_MODULUS_DEGREE);
  params.setCoeffModulus(
    seal.CoeffModulus.Create(
      POLY_MODULUS_DEGREE,
      Int32Array.from(COEFF_MOD_BIT_SIZES),
    ),
  );
  context = seal.Context(params, true, seal.SecurityLevel.tc128);
  if (!context.parametersSet()) {
    throw new Error(
      "SEAL EncryptionParameters not valid — check poly_modulus_degree / coeff_mod chain",
    );
  }
  encoder = seal.CKKSEncoder(context);
  evaluator = seal.Evaluator(context);
  scale = Math.pow(2, SCALE_BITS);
  console.log(
    `[he-server] SEAL ready: N=${POLY_MODULUS_DEGREE}, scale=2^${SCALE_BITS}, slots=${encoder.slotCount}`,
  );
}

function preencodeItemFactorColumns() {
  // Encode column j of item_factors as a PlainText of length n_items so we can
  // do plain-ciphertext multiplication directly against each encrypted user
  // dimension. n_items < slotCount, the rest of the slots are zero-filled.
  itemFactorCols = [];
  for (let j = 0; j < nFactors; j++) {
    const col = new Float64Array(encoder.slotCount);
    for (let i = 0; i < nItems; i++) col[i] = itemFactors[i][j];
    const plain = seal.PlainText();
    encoder.encode(col, scale, plain);
    itemFactorCols.push(plain);
  }
  console.log(`[he-server] pre-encoded ${itemFactorCols.length} item-factor columns`);
}

function loadCiphertextFromB64(b64) {
  const ct = seal.CipherText();
  ct.load(context, b64);
  return ct;
}

// ── homomorphic scoring ─────────────────────────────────────────────────────

function homomorphicDotProduct(encDimsB64) {
  if (encDimsB64.length !== nFactors) {
    throw new Error(
      `expected ${nFactors} encrypted dims, got ${encDimsB64.length}`,
    );
  }

  let scores = null;
  for (let j = 0; j < nFactors; j++) {
    const encJ = loadCiphertextFromB64(encDimsB64[j]);
    const product = seal.CipherText();

    // Plain-ciphertext multiplication (ciphertext stays 2-component, no relin
    // needed). node-seal has no *Inplace methods — alias source/destination.
    evaluator.multiplyPlain(encJ, itemFactorCols[j], product);
    evaluator.rescaleToNext(product, product);
    // Every product is rescaled by the same prime, so all 20 scales match
    // bit-for-bit; accumulator addition needs no manual setScale.

    if (scores === null) {
      scores = product;
    } else {
      evaluator.add(scores, product, scores);
      product.delete();
    }
    encJ.delete();
  }
  return scores;
}

// ── HTTP ────────────────────────────────────────────────────────────────────

async function main() {
  seal = await SEAL();
  setupSEAL();
  await fetchItemFactors();
  preencodeItemFactorColumns();

  const app = express();
  app.use(cors());
  // 20 broadcast ciphertexts at N=8192 add up to several MB even compressed.
  app.use(express.json({ limit: "64mb" }));

  app.get("/health", (_req, res) => {
    res.json({
      status: "ok",
      params: {
        poly_modulus_degree: POLY_MODULUS_DEGREE,
        coeff_mod_bit_sizes: COEFF_MOD_BIT_SIZES,
        scale_bits: SCALE_BITS,
      },
      model: { n_items: nItems, n_factors: nFactors },
    });
  });

  app.get("/params", (_req, res) => {
    res.json({
      poly_modulus_degree: POLY_MODULUS_DEGREE,
      coeff_mod_bit_sizes: COEFF_MOD_BIT_SIZES,
      scale_bits: SCALE_BITS,
      n_items: nItems,
      n_factors: nFactors,
    });
  });

  app.post("/recommend_encrypted", (req, res) => {
    const { encrypted_dims } = req.body || {};
    if (!Array.isArray(encrypted_dims) || encrypted_dims.length === 0) {
      return res.status(400).json({
        error: "missing or empty 'encrypted_dims' (expected array of base64 ciphertexts)",
      });
    }

    let scores;
    const t0 = process.hrtime.bigint();
    try {
      scores = homomorphicDotProduct(encrypted_dims);
    } catch (err) {
      console.error("[he-server] HE error:", err);
      return res.status(400).json({ error: String(err.message || err) });
    }
    const t1 = process.hrtime.bigint();

    const b64 = scores.save();
    scores.delete();

    const inferenceMs = Number(t1 - t0) / 1e6;
    res.json({
      encrypted_scores: b64,
      n_items: nItems,
      n_factors: nFactors,
      inference_ms: Number(inferenceMs.toFixed(3)),
    });
  });

  app.listen(PORT, () => {
    console.log(`[he-server] listening on http://localhost:${PORT}`);
    console.log(`            POST /recommend_encrypted`);
    console.log(`            GET  /params`);
    console.log(`            GET  /health`);
  });
}

main().catch((err) => {
  console.error("[he-server] fatal:", err);
  process.exit(1);
});
