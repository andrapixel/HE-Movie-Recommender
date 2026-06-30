/*
 * benchmark_scaling.js — how encrypted dot-product scoring scales.
 *
 * Two sweeps plus one real-data anchor:
 *
 *   1. CATALOGUE SIZE  — n_items from 512 to 16,384 (n_factors fixed at 20).
 *      Crosses the CKKS slot-count wall: at N=8192 a ciphertext has 4,096
 *      slots, so any catalogue larger than that must be SHARDED across
 *      several score ciphertexts. This benchmark implements that sharding
 *      and shows the resulting staircase in server cost and download size.
 *
 *   2. MODEL DIMENSIONALITY — n_factors in {10,20,50,100} (n_items fixed).
 *      With the broadcast encoding, n_factors = number of ciphertexts
 *      uploaded, so upload / encrypt / inference all grow linearly with it.
 *
 *   3. ML-1M ANCHOR — if models/ml-1m/item_factors.npy exists (built by
 *      'python train.py --dataset ml-1m'), the real 3,706-item model is run
 *      through the same pipeline to confirm the synthetic curve predicts
 *      real-data cost.
 *
 * Encoding: broadcast (the live system's method). The slot-count wall
 * affects the score ciphertext and so applies identically to the diagonal
 * encoding; only broadcast is measured here to keep the study focused.
 *
 * Standalone — no FastAPI / sidecar needed. Output: results/scaling.json
 * Render with:  python plot_scaling.py
 *
 * Run:  npm run benchmark:scaling
 */

const fs = require("fs");
const path = require("path");
const SEAL = require("node-seal");

// ── configuration ────────────────────────────────────────────────────────────
const POLY_MODULUS_DEGREE = 8192;
const COEFF_MOD_BIT_SIZES = [60, 40, 40, 60];
const SCALE_BITS = 40;

const RESULTS_DIR = path.join(__dirname, "..", "results");
const ML1M_MODEL = path.join(
  __dirname,
  "..",
  "models",
  "ml-1m",
  "item_factors.npy",
);

const N_ITEMS_SWEEP = [
  512, 1024, 1682, 2048, 3706, 4096, 6144, 8192, 10681, 12288, 16384,
];
const N_ITEMS_FIXED_FACTORS = 20;
const N_FACTORS_SWEEP = [10, 20, 50, 100];
const N_FACTORS_FIXED_ITEMS = 4000;

const TRIALS = 8;
const WARMUP = 2;
const WATCHLIST_SIZE = 5;
const TOP_K = 10;
const SEED = 42;

// ── seeded RNG ───────────────────────────────────────────────────────────────
function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── minimal .npy reader (float64, C-order) ───────────────────────────────────
function readNpy(file) {
  const buf = fs.readFileSync(file);
  if (buf.toString("latin1", 0, 6) !== "\x93NUMPY") {
    throw new Error(`${file} is not a .npy file`);
  }
  const major = buf[6];
  let headerLen, headerStart;
  if (major === 1) {
    headerLen = buf.readUInt16LE(8);
    headerStart = 10;
  } else {
    headerLen = buf.readUInt32LE(8);
    headerStart = 12;
  }
  const header = buf.toString("latin1", headerStart, headerStart + headerLen);
  const descr = header.match(/'descr':\s*'([^']+)'/);
  const fortran = header.match(/'fortran_order':\s*(True|False)/);
  const shape = header.match(/'shape':\s*\(([^)]*)\)/);
  if (!descr || !fortran || !shape) throw new Error("cannot parse .npy header");
  if (descr[1] !== "<f8") throw new Error(`expected <f8, got ${descr[1]}`);
  if (fortran[1] !== "False")
    throw new Error("fortran_order=True not supported");
  const dims = shape[1]
    .split(",")
    .map((s) => s.trim())
    .filter((s) => s.length)
    .map(Number);
  const [rows, cols] = dims;
  const out = [];
  let off = headerStart + headerLen;
  for (let i = 0; i < rows; i++) {
    const row = new Array(cols);
    for (let j = 0; j < cols; j++) {
      row[j] = buf.readDoubleLE(off);
      off += 8;
    }
    out.push(row);
  }
  return { rows, cols, data: out };
}

// ── numeric helpers ──────────────────────────────────────────────────────────
function l2normalise(v) {
  let n = 0;
  for (const x of v) n += x * x;
  n = Math.sqrt(n);
  return n > 0 ? v.map((x) => x / n) : v;
}

function plaintextScores(userVec, itemFactors, nItems) {
  const out = new Array(nItems);
  for (let i = 0; i < nItems; i++) {
    let s = 0;
    const row = itemFactors[i];
    for (let j = 0; j < row.length; j++) s += row[j] * userVec[j];
    out[i] = s;
  }
  return out;
}

function topKIndices(scores, k) {
  return scores
    .map((v, i) => [v, i])
    .sort((a, b) => b[0] - a[0])
    .slice(0, k)
    .map((p) => p[1]);
}

function overlapCount(a, b) {
  const sb = new Set(b);
  return a.filter((x) => sb.has(x)).length;
}

function stats(arr) {
  const n = arr.length;
  const mean = arr.reduce((s, x) => s + x, 0) / n;
  const variance = arr.reduce((s, x) => s + (x - mean) ** 2, 0) / n;
  return { mean, std: Math.sqrt(variance) };
}

function nowMs() {
  return Number(process.hrtime.bigint()) / 1e6;
}

// ── synthetic model — random non-negative, L2-normalised rows ────────────────
function syntheticItemFactors(nItems, nFactors, rng) {
  const m = new Array(nItems);
  for (let i = 0; i < nItems; i++) {
    const row = new Array(nFactors);
    let norm = 0;
    for (let j = 0; j < nFactors; j++) {
      row[j] = rng();
      norm += row[j] * row[j];
    }
    norm = Math.sqrt(norm) || 1;
    for (let j = 0; j < nFactors; j++) row[j] /= norm;
    m[i] = row;
  }
  return m;
}

function userVectorFrom(itemFactors, nItems, nFactors, rng) {
  const acc = new Array(nFactors).fill(0);
  for (let w = 0; w < WATCHLIST_SIZE; w++) {
    const idx = Math.floor(rng() * nItems);
    for (let j = 0; j < nFactors; j++) acc[j] += itemFactors[idx][j];
  }
  for (let j = 0; j < nFactors; j++) acc[j] /= WATCHLIST_SIZE;
  return l2normalise(acc);
}

// ── SEAL scaffolding ─────────────────────────────────────────────────────────
function buildSeal(seal) {
  const parms = seal.EncryptionParameters(seal.SchemeType.ckks);
  parms.setPolyModulusDegree(POLY_MODULUS_DEGREE);
  parms.setCoeffModulus(
    seal.CoeffModulus.Create(
      POLY_MODULUS_DEGREE,
      Int32Array.from(COEFF_MOD_BIT_SIZES),
    ),
  );
  const context = seal.Context(parms, true, seal.SecurityLevel.tc128);
  if (!context.parametersSet()) throw new Error("CKKS parameters invalid");
  const keyGen = seal.KeyGenerator(context);
  const secretKey = keyGen.secretKey();
  const publicKey = keyGen.createPublicKey();
  const encoder = seal.CKKSEncoder(context);
  const encryptor = seal.Encryptor(context, publicKey);
  const decryptor = seal.Decryptor(context, secretKey);
  const evaluator = seal.Evaluator(context);
  const scale = Math.pow(2, SCALE_BITS);
  return {
    seal,
    context,
    encoder,
    encryptor,
    decryptor,
    evaluator,
    scale,
    slotCount: encoder.slotCount,
  };
}

// ── broadcast encoding with multi-ciphertext sharding ────────────────────────
// Each factor dimension is encrypted ONCE as a full-slot broadcast — the value
// is the same in every slot, so the one ciphertext serves every shard.
function broadcastEncryptFull(env, userVec) {
  const { seal, encoder, encryptor, scale, slotCount } = env;
  const out = [];
  for (const u of userVec) {
    const arr = new Float64Array(slotCount);
    arr.fill(u);
    const plain = seal.PlainText();
    encoder.encode(arr, scale, plain);
    const cipher = seal.CipherText();
    encryptor.encrypt(plain, cipher);
    out.push(cipher.save());
    plain.delete();
    cipher.delete();
  }
  return out;
}

// Server: one score ciphertext per shard of <= slotCount items.
function broadcastServerSharded(
  env,
  encDimsB64,
  itemFactors,
  nItems,
  nFactors,
) {
  const { seal, context, encoder, evaluator, scale, slotCount } = env;
  const nShards = Math.ceil(nItems / slotCount);

  const encDims = encDimsB64.map((b) => {
    const c = seal.CipherText();
    c.load(context, b);
    return c;
  });

  const shardB64 = [];
  for (let s = 0; s < nShards; s++) {
    const start = s * slotCount;
    const shardSize = Math.min(nItems, start + slotCount) - start;

    let scores = null;
    for (let j = 0; j < nFactors; j++) {
      const col = new Float64Array(slotCount); // zero-padded past shardSize
      for (let i = 0; i < shardSize; i++) col[i] = itemFactors[start + i][j];
      const colPlain = seal.PlainText();
      encoder.encode(col, scale, colPlain);

      const product = seal.CipherText();
      evaluator.multiplyPlain(encDims[j], colPlain, product);
      evaluator.rescaleToNext(product, product);
      colPlain.delete();

      if (scores === null) {
        scores = product;
      } else {
        evaluator.add(scores, product, scores);
        product.delete();
      }
    }
    shardB64.push(scores.save());
    scores.delete();
  }
  encDims.forEach((c) => c.delete());
  return shardB64;
}

function decryptSharded(env, shardB64, nItems) {
  const { seal, context, decryptor, encoder, slotCount } = env;
  const scores = new Array(nItems);
  for (let s = 0; s < shardB64.length; s++) {
    const cipher = seal.CipherText();
    cipher.load(context, shardB64[s]);
    const plain = seal.PlainText();
    decryptor.decrypt(cipher, plain);
    const decoded = encoder.decode(plain);
    const start = s * slotCount;
    const shardSize = Math.min(nItems, start + slotCount) - start;
    for (let i = 0; i < shardSize; i++) scores[start + i] = decoded[i];
    cipher.delete();
    plain.delete();
  }
  return scores;
}

// ── one measured query ───────────────────────────────────────────────────────
function runQuery(env, itemFactors, nItems, nFactors, rng) {
  const userVec = userVectorFrom(itemFactors, nItems, nFactors, rng);
  const refScores = plaintextScores(userVec, itemFactors, nItems);
  const refTop = topKIndices(refScores, TOP_K);

  const tE0 = nowMs();
  const encB64 = broadcastEncryptFull(env, userVec);
  const tE1 = nowMs();

  const tI0 = nowMs();
  const shardB64 = broadcastServerSharded(
    env,
    encB64,
    itemFactors,
    nItems,
    nFactors,
  );
  const tI1 = nowMs();

  const tD0 = nowMs();
  const heScores = decryptSharded(env, shardB64, nItems);
  const tD1 = nowMs();

  let maxErr = 0;
  for (let i = 0; i < nItems; i++) {
    maxErr = Math.max(maxErr, Math.abs(heScores[i] - refScores[i]));
  }
  const overlap = overlapCount(refTop, topKIndices(heScores, TOP_K));

  return {
    encryptMs: tE1 - tE0,
    inferenceMs: tI1 - tI0,
    decryptMs: tD1 - tD0,
    uploadBytes: encB64.reduce((s, b) => s + b.length, 0),
    downloadBytes: shardB64.reduce((s, b) => s + b.length, 0),
    shards: shardB64.length,
    maxErr,
    overlap,
  };
}

function measure(env, itemFactors, nItems, nFactors) {
  const rng = mulberry32(SEED + nItems * 7 + nFactors);
  for (let w = 0; w < WARMUP; w++)
    runQuery(env, itemFactors, nItems, nFactors, rng);
  const rows = [];
  for (let t = 0; t < TRIALS; t++) {
    rows.push(runQuery(env, itemFactors, nItems, nFactors, rng));
  }
  return {
    n_items: nItems,
    n_factors: nFactors,
    shards: rows[0].shards,
    encrypt_ms: stats(rows.map((r) => r.encryptMs)),
    inference_ms: stats(rows.map((r) => r.inferenceMs)),
    decrypt_ms: stats(rows.map((r) => r.decryptMs)),
    upload_bytes: Math.round(stats(rows.map((r) => r.uploadBytes)).mean),
    download_bytes: Math.round(stats(rows.map((r) => r.downloadBytes)).mean),
    max_error: Math.max(...rows.map((r) => r.maxErr)),
    top10_overlap: stats(rows.map((r) => r.overlap)).mean,
  };
}

// ── main ─────────────────────────────────────────────────────────────────────
async function main() {
  console.log("Scaling benchmark — encrypted dot-product scoring");
  console.log("=================================================");
  console.log(`params: N=${POLY_MODULUS_DEGREE}, scale=2^${SCALE_BITS}`);

  const seal = await SEAL();
  const env = buildSeal(seal);
  console.log(`slot count: ${env.slotCount} (the catalogue-size wall)\n`);

  const rng = mulberry32(SEED);

  // ── Sweep 1 — catalogue size ───────────────────────────────────────────────
  console.log(`Sweep 1 — catalogue size (n_factors=${N_ITEMS_FIXED_FACTORS})`);
  const itemsSweep = [];
  for (const nItems of N_ITEMS_SWEEP) {
    const itemFactors = syntheticItemFactors(
      nItems,
      N_ITEMS_FIXED_FACTORS,
      rng,
    );
    const r = measure(env, itemFactors, nItems, N_ITEMS_FIXED_FACTORS);
    itemsSweep.push(r);
    console.log(
      `  n_items=${String(nItems).padStart(6)}  shards=${r.shards}  ` +
        `inference=${r.inference_ms.mean.toFixed(0).padStart(5)}ms  ` +
        `download=${(r.download_bytes / 1024).toFixed(0).padStart(5)}KB  ` +
        `overlap=${r.top10_overlap.toFixed(1)}/10`,
    );
  }

  // ── Sweep 2 — model dimensionality ────────────────────────────────────────
  console.log(
    `\nSweep 2 — model dimensionality (n_items=${N_FACTORS_FIXED_ITEMS})`,
  );
  const factorsSweep = [];
  for (const nFactors of N_FACTORS_SWEEP) {
    const itemFactors = syntheticItemFactors(
      N_FACTORS_FIXED_ITEMS,
      nFactors,
      rng,
    );
    const r = measure(env, itemFactors, N_FACTORS_FIXED_ITEMS, nFactors);
    factorsSweep.push(r);
    console.log(
      `  n_factors=${String(nFactors).padStart(4)}  ` +
        `upload=${(r.upload_bytes / 1024 / 1024).toFixed(2).padStart(6)}MB  ` +
        `encrypt=${r.encrypt_ms.mean.toFixed(0).padStart(5)}ms  ` +
        `inference=${r.inference_ms.mean.toFixed(0).padStart(5)}ms`,
    );
  }

  // ── ML-1M anchor ──────────────────────────────────────────────────────────
  let anchor = null;
  if (fs.existsSync(ML1M_MODEL)) {
    const model = readNpy(ML1M_MODEL);
    anchor = measure(env, model.data, model.rows, model.cols);
    console.log(
      `\nML-1M anchor — real model ${model.rows}×${model.cols}  ` +
        `inference=${anchor.inference_ms.mean.toFixed(0)}ms  ` +
        `overlap=${anchor.top10_overlap.toFixed(1)}/10`,
    );
  } else {
    console.log(
      `\nML-1M anchor skipped — ${path.relative(process.cwd(), ML1M_MODEL)} not found.`,
    );
    console.log(
      "  (run: python prepare_datasets.py && python train.py --dataset ml-1m)",
    );
  }

  // ── write JSON ────────────────────────────────────────────────────────────
  if (!fs.existsSync(RESULTS_DIR))
    fs.mkdirSync(RESULTS_DIR, { recursive: true });
  const payload = {
    generated: new Date().toISOString(),
    params: {
      poly_modulus_degree: POLY_MODULUS_DEGREE,
      coeff_mod_bit_sizes: COEFF_MOD_BIT_SIZES,
      scale_bits: SCALE_BITS,
    },
    slot_count: env.slotCount,
    trials: TRIALS,
    warmup: WARMUP,
    n_items_sweep: {
      fixed_n_factors: N_ITEMS_FIXED_FACTORS,
      points: itemsSweep,
    },
    n_factors_sweep: {
      fixed_n_items: N_FACTORS_FIXED_ITEMS,
      points: factorsSweep,
    },
    ml1m_anchor: anchor,
  };
  const jsonPath = path.join(RESULTS_DIR, "scaling.json");
  fs.writeFileSync(jsonPath, JSON.stringify(payload, null, 2));
  console.log(`\nwrote ${jsonPath}`);
  console.log("render the figures with:  python plot_scaling.py");

  // accuracy gate
  const worst = Math.min(
    ...itemsSweep.map((r) => r.top10_overlap),
    ...factorsSweep.map((r) => r.top10_overlap),
  );
  if (worst < 9) {
    console.error(
      `\nWARNING — lowest top-10 overlap was ${worst.toFixed(1)}/10.`,
    );
    process.exit(1);
  }
  console.log("\nOK — sharded scoring numerically correct across all sizes.");
}

main().catch((err) => {
  console.error("\nFAIL — exception:", err);
  process.exit(1);
});
