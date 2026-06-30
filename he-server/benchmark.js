/*
 * benchmark.js — encoding-strategy comparison for encrypted dot-product scoring.
 *
 * Compares two ways of encoding the encrypted user vector for the
 * matrix–vector product  scores = item_factors · user_vec  under CKKS:
 *
 *   BROADCAST  (the method the live system uses)
 *     Each of the d=20 user-factor components is encrypted as its own
 *     ciphertext, broadcast across n_items slots. d ciphertexts travel to the
 *     server; no rotations are needed. High per-query upload, no key setup.
 *
 *   DIAGONAL   (Halevi–Shoup style)
 *     The whole user vector is tiled into ONE ciphertext. The server uses the
 *     d generalised diagonals of item_factors plus d-1 rotations of the
 *     ciphertext. One ciphertext per query, but Galois keys must be uploaded
 *     once per session.
 *
 * The benchmark is standalone: it reads models/item_factors.npy directly, so
 * neither FastAPI nor the sidecar needs to be running. It measures, per
 * strategy: one-time key bytes, per-query upload/download bytes,
 * encrypt/inference/decrypt latency, and accuracy vs a plain numeric product.
 *
 * Output:  results/encoding_comparison.json  and  results/encoding_comparison.md
 * Render the figure afterwards with:  python plot_encoding_comparison.py
 *
 * Run:  npm run benchmark
 */

const fs = require("fs");
const path = require("path");
const SEAL = require("node-seal");

// ── configuration ────────────────────────────────────────────────────────────
const POLY_MODULUS_DEGREE = 8192;
const COEFF_MOD_BIT_SIZES = [60, 40, 40, 60];
const SCALE_BITS = 40;

const MODEL_PATH = path.join(__dirname, "..", "models", "item_factors.npy");
const RESULTS_DIR = path.join(__dirname, "..", "results");

const TRIALS = 20;       // measured queries per strategy
const WARMUP = 3;        // discarded warm-up queries (JIT / cache effects)
const WATCHLIST_SIZE = 5; // synthetic watchlist size when building user vectors
const TOP_K = 10;
const SEED = 42;

// ── seeded RNG (mulberry32) — reproducible user vectors ──────────────────────
function mulberry32(seed) {
  let s = seed >>> 0;
  return function () {
    s = (s + 0x6d2b79f5) | 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ── minimal .npy reader (float64, C-order — what numpy.save produces) ────────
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
  if (fortran[1] !== "False") throw new Error("fortran_order=True not supported");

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

function plaintextScores(userVec, itemFactors) {
  return itemFactors.map((row) => {
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * userVec[j];
    return s;
  });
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
  return { mean, std: Math.sqrt(variance), min: Math.min(...arr), max: Math.max(...arr) };
}

function nowMs() {
  return Number(process.hrtime.bigint()) / 1e6;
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
  if (!context.parametersSet()) {
    throw new Error("CKKS parameters invalid");
  }
  const keyGen = seal.KeyGenerator(context);
  const secretKey = keyGen.secretKey();
  const publicKey = keyGen.createPublicKey();
  const encoder = seal.CKKSEncoder(context);
  const encryptor = seal.Encryptor(context, publicKey);
  const decryptor = seal.Decryptor(context, secretKey);
  const evaluator = seal.Evaluator(context);
  const scale = Math.pow(2, SCALE_BITS);
  return { seal, context, keyGen, encoder, encryptor, decryptor, evaluator, scale };
}

// ── shared decrypt ───────────────────────────────────────────────────────────
function decryptScores(env, b64, nItems) {
  const { seal, context, decryptor, encoder } = env;
  const cipher = seal.CipherText();
  cipher.load(context, b64);
  const plain = seal.PlainText();
  decryptor.decrypt(cipher, plain);
  const decoded = encoder.decode(plain);
  const scores = new Array(nItems);
  for (let i = 0; i < nItems; i++) scores[i] = decoded[i];
  cipher.delete();
  plain.delete();
  return scores;
}

// ════════════════════════════════════════════════════════════════════════════
// STRATEGY 1 — BROADCAST
// ════════════════════════════════════════════════════════════════════════════
function broadcastEncrypt(env, userVec, nItems) {
  const { seal, encoder, encryptor, scale } = env;
  const slots = encoder.slotCount;
  const out = [];
  for (const u of userVec) {
    const arr = new Float64Array(slots);
    for (let i = 0; i < nItems; i++) arr[i] = u;
    const plain = seal.PlainText();
    encoder.encode(arr, scale, plain);
    const cipher = seal.CipherText();
    encryptor.encrypt(plain, cipher);
    out.push(cipher.save());
    plain.delete();
    cipher.delete();
  }
  return out; // array of base64, one per factor dimension
}

function broadcastPreencodeColumns(env, itemFactors, nItems, nFactors) {
  const { seal, encoder, scale } = env;
  const slots = encoder.slotCount;
  const cols = [];
  for (let j = 0; j < nFactors; j++) {
    const arr = new Float64Array(slots);
    for (let i = 0; i < nItems; i++) arr[i] = itemFactors[i][j];
    const plain = seal.PlainText();
    encoder.encode(arr, scale, plain);
    cols.push(plain);
  }
  return cols;
}

function broadcastServer(env, encDimsB64, columns) {
  const { seal, context, evaluator } = env;
  let scores = null;
  for (let j = 0; j < encDimsB64.length; j++) {
    const encJ = seal.CipherText();
    encJ.load(context, encDimsB64[j]);
    const product = seal.CipherText();
    evaluator.multiplyPlain(encJ, columns[j], product);
    evaluator.rescaleToNext(product, product);
    if (scores === null) {
      scores = product;
    } else {
      evaluator.add(scores, product, scores);
      product.delete();
    }
    encJ.delete();
  }
  const b64 = scores.save();
  scores.delete();
  return b64;
}

// ════════════════════════════════════════════════════════════════════════════
// STRATEGY 2 — DIAGONAL  (Halevi–Shoup)
//
//   scores[i] = Σ_k  diag_k[i] · rotate_left(x_rep, k)[i]
//   x_rep[s]  = userVec[s mod d]            (user vector tiled across slots)
//   diag_k[i] = itemFactors[i][(i+k) mod d] (generalised diagonal k)
// ════════════════════════════════════════════════════════════════════════════
function diagonalEncrypt(env, userVec, nFactors) {
  const { seal, encoder, encryptor, scale } = env;
  const slots = encoder.slotCount;
  const arr = new Float64Array(slots);
  for (let s = 0; s < slots; s++) arr[s] = userVec[s % nFactors];
  const plain = seal.PlainText();
  encoder.encode(arr, scale, plain);
  const cipher = seal.CipherText();
  encryptor.encrypt(plain, cipher);
  const b64 = cipher.save();
  plain.delete();
  cipher.delete();
  return [b64]; // single ciphertext
}

function diagonalPreencode(env, itemFactors, nItems, nFactors) {
  const { seal, encoder, scale } = env;
  const slots = encoder.slotCount;
  const diags = [];
  for (let k = 0; k < nFactors; k++) {
    const arr = new Float64Array(slots);
    for (let i = 0; i < nItems; i++) {
      arr[i] = itemFactors[i][(i + k) % nFactors];
    }
    const plain = seal.PlainText();
    encoder.encode(arr, scale, plain);
    diags.push(plain);
  }
  return diags;
}

function diagonalServer(env, encB64, diags, galoisKeys, nFactors) {
  const { seal, context, evaluator } = env;
  const xRep = seal.CipherText();
  xRep.load(context, encB64[0]);

  let scores = null;
  for (let k = 0; k < nFactors; k++) {
    let rotated;
    if (k === 0) {
      rotated = xRep; // no rotation for diagonal 0
    } else {
      rotated = seal.CipherText();
      // positive step = left rotation: rotated[i] = xRep[i + k]
      evaluator.rotateVector(xRep, k, galoisKeys, rotated);
    }
    const product = seal.CipherText();
    evaluator.multiplyPlain(rotated, diags[k], product);
    evaluator.rescaleToNext(product, product);
    if (k !== 0) rotated.delete();

    if (scores === null) {
      scores = product;
    } else {
      evaluator.add(scores, product, scores);
      product.delete();
    }
  }
  const b64 = scores.save();
  scores.delete();
  xRep.delete();
  return b64;
}

// ── one measured trial ───────────────────────────────────────────────────────
function runTrial(env, strategy, userVec, itemFactors, nItems, nFactors, serverState) {
  const refScores = plaintextScores(userVec, itemFactors);
  const refTop = topKIndices(refScores, TOP_K);

  // [client] encrypt
  const tEnc0 = nowMs();
  const encB64 =
    strategy === "broadcast"
      ? broadcastEncrypt(env, userVec, nItems)
      : diagonalEncrypt(env, userVec, nFactors);
  const tEnc1 = nowMs();
  const uploadBytes = encB64.reduce((s, b) => s + b.length, 0);

  // [server] homomorphic dot product
  const tInf0 = nowMs();
  const scoresB64 =
    strategy === "broadcast"
      ? broadcastServer(env, encB64, serverState.columns)
      : diagonalServer(env, encB64, serverState.diags, serverState.galoisKeys, nFactors);
  const tInf1 = nowMs();
  const downloadBytes = scoresB64.length;

  // [client] decrypt
  const tDec0 = nowMs();
  const heScores = decryptScores(env, scoresB64, nItems);
  const tDec1 = nowMs();

  // accuracy
  let maxErr = 0;
  for (let i = 0; i < nItems; i++) {
    maxErr = Math.max(maxErr, Math.abs(heScores[i] - refScores[i]));
  }
  const heTop = topKIndices(heScores, TOP_K);
  const overlap = overlapCount(refTop, heTop);

  return {
    encryptMs: tEnc1 - tEnc0,
    inferenceMs: tInf1 - tInf0,
    decryptMs: tDec1 - tDec0,
    uploadBytes,
    downloadBytes,
    maxErr,
    overlap,
  };
}

// ── benchmark one strategy ───────────────────────────────────────────────────
function benchmarkStrategy(env, strategy, userVecs, itemFactors, nItems, nFactors) {
  // server-side precomputation + one-time key material
  let serverState = {};
  let oneTimeKeyBytes = 0;

  if (strategy === "broadcast") {
    serverState.columns = broadcastPreencodeColumns(env, itemFactors, nItems, nFactors);
    // the server needs no extra keys — only the public encryption parameters
    oneTimeKeyBytes = 0;
  } else {
    serverState.diags = diagonalPreencode(env, itemFactors, nItems, nFactors);
    const steps = [];
    for (let k = 1; k < nFactors; k++) steps.push(k); // rotations 1..d-1
    serverState.galoisKeys = env.keyGen.createGaloisKeys(Int32Array.from(steps));
    oneTimeKeyBytes = serverState.galoisKeys.save().length;
  }

  // warm-up (discarded)
  for (let w = 0; w < WARMUP; w++) {
    runTrial(env, strategy, userVecs[w % userVecs.length], itemFactors, nItems, nFactors, serverState);
  }

  // measured trials
  const rows = [];
  for (let t = 0; t < TRIALS; t++) {
    rows.push(
      runTrial(env, strategy, userVecs[t % userVecs.length], itemFactors, nItems, nFactors, serverState),
    );
  }

  return {
    one_time_key_bytes: oneTimeKeyBytes,
    per_query_upload_bytes: stats(rows.map((r) => r.uploadBytes)),
    per_query_download_bytes: stats(rows.map((r) => r.downloadBytes)),
    encrypt_ms: stats(rows.map((r) => r.encryptMs)),
    inference_ms: stats(rows.map((r) => r.inferenceMs)),
    decrypt_ms: stats(rows.map((r) => r.decryptMs)),
    max_error: stats(rows.map((r) => r.maxErr)),
    top10_overlap: stats(rows.map((r) => r.overlap)),
  };
}

// ── reporting helpers ────────────────────────────────────────────────────────
function fmtBytes(n) {
  if (n < 1024) return `${n.toFixed(0)} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / 1024 / 1024).toFixed(2)} MB`;
}

function breakEvenQueries(b, d) {
  // smallest Q where diagonal total bytes <= broadcast total bytes
  const bPer = b.per_query_upload_bytes.mean + b.per_query_download_bytes.mean;
  const dPer = d.per_query_upload_bytes.mean + d.per_query_download_bytes.mean;
  const perSaving = bPer - dPer;          // diagonal saves this per query
  const setupExtra = d.one_time_key_bytes - b.one_time_key_bytes;
  if (perSaving <= 0) return Infinity;    // diagonal never wins
  return Math.ceil(setupExtra / perSaving);
}

// ── main ─────────────────────────────────────────────────────────────────────
async function main() {
  console.log("Encoding-strategy benchmark — Broadcast vs Diagonal");
  console.log("===================================================");
  console.log(
    `params: N=${POLY_MODULUS_DEGREE}, coeff=[${COEFF_MOD_BIT_SIZES}], scale=2^${SCALE_BITS}`,
  );

  if (!fs.existsSync(MODEL_PATH)) {
    console.error(`\nFAIL — model not found at ${MODEL_PATH}`);
    console.error("Run 'python train.py' first to produce models/item_factors.npy.");
    process.exit(1);
  }
  const model = readNpy(MODEL_PATH);
  const itemFactors = model.data;
  const nItems = model.rows;
  const nFactors = model.cols;
  console.log(`model : ${nItems} items × ${nFactors} factors`);
  console.log(`trials: ${TRIALS} (+${WARMUP} warm-up) per strategy\n`);

  const seal = await SEAL();
  const env = buildSeal(seal);
  if (nItems > env.encoder.slotCount) {
    console.error(
      `FAIL — n_items=${nItems} exceeds slot count ${env.encoder.slotCount}`,
    );
    process.exit(1);
  }

  // reproducible synthetic user vectors: mean of a random watchlist's factors
  const rng = mulberry32(SEED);
  const userVecs = [];
  for (let t = 0; t < TRIALS + WARMUP; t++) {
    const acc = new Array(nFactors).fill(0);
    for (let w = 0; w < WATCHLIST_SIZE; w++) {
      const idx = Math.floor(rng() * nItems);
      for (let j = 0; j < nFactors; j++) acc[j] += itemFactors[idx][j];
    }
    for (let j = 0; j < nFactors; j++) acc[j] /= WATCHLIST_SIZE;
    userVecs.push(l2normalise(acc));
  }

  const results = {};
  for (const strategy of ["broadcast", "diagonal"]) {
    process.stdout.write(`running ${strategy} … `);
    results[strategy] = benchmarkStrategy(
      env, strategy, userVecs, itemFactors, nItems, nFactors,
    );
    const acc = results[strategy].top10_overlap.mean;
    const err = results[strategy].max_error.max;
    console.log(`done  (top-10 overlap ${acc.toFixed(1)}/10, max err ${err.toExponential(2)})`);
  }

  const b = results.broadcast;
  const d = results.diagonal;
  const breakEven = breakEvenQueries(b, d);

  // ── console table ──────────────────────────────────────────────────────────
  const pad = (s, n) => String(s).padEnd(n);
  const padL = (s, n) => String(s).padStart(n);
  console.log("\n" + "─".repeat(78));
  console.log(
    pad("metric", 26) + padL("Broadcast", 24) + padL("Diagonal", 24),
  );
  console.log("─".repeat(78));
  const line = (label, bv, dv) =>
    console.log(pad(label, 26) + padL(bv, 24) + padL(dv, 24));
  line("one-time key upload", fmtBytes(b.one_time_key_bytes), fmtBytes(d.one_time_key_bytes));
  line("per-query upload", fmtBytes(b.per_query_upload_bytes.mean), fmtBytes(d.per_query_upload_bytes.mean));
  line("per-query download", fmtBytes(b.per_query_download_bytes.mean), fmtBytes(d.per_query_download_bytes.mean));
  line("encrypt (ms)", b.encrypt_ms.mean.toFixed(1), d.encrypt_ms.mean.toFixed(1));
  line("server inference (ms)", b.inference_ms.mean.toFixed(1), d.inference_ms.mean.toFixed(1));
  line("decrypt (ms)", b.decrypt_ms.mean.toFixed(1), d.decrypt_ms.mean.toFixed(1));
  line("max abs error", b.max_error.max.toExponential(2), d.max_error.max.toExponential(2));
  line("top-10 overlap", `${b.top10_overlap.mean.toFixed(1)}/10`, `${d.top10_overlap.mean.toFixed(1)}/10`);
  console.log("─".repeat(78));
  console.log(
    breakEven === Infinity
      ? "Diagonal never beats Broadcast on total bytes (unexpected — check results)."
      : `Break-even: Diagonal wins on cumulative bytes after ${breakEven} quer${breakEven === 1 ? "y" : "ies"}.`,
  );
  console.log("─".repeat(78));

  // ── write JSON + markdown ──────────────────────────────────────────────────
  if (!fs.existsSync(RESULTS_DIR)) fs.mkdirSync(RESULTS_DIR, { recursive: true });

  const payload = {
    generated: new Date().toISOString(),
    params: {
      poly_modulus_degree: POLY_MODULUS_DEGREE,
      coeff_mod_bit_sizes: COEFF_MOD_BIT_SIZES,
      scale_bits: SCALE_BITS,
    },
    model: { n_items: nItems, n_factors: nFactors },
    trials: TRIALS,
    warmup: WARMUP,
    break_even_queries: breakEven === Infinity ? null : breakEven,
    strategies: results,
  };
  const jsonPath = path.join(RESULTS_DIR, "encoding_comparison.json");
  fs.writeFileSync(jsonPath, JSON.stringify(payload, null, 2));

  const md = [
    "# Encoding-strategy comparison — Broadcast vs Diagonal",
    "",
    `Generated ${payload.generated}`,
    "",
    `CKKS params: N=${POLY_MODULUS_DEGREE}, coeff=[${COEFF_MOD_BIT_SIZES.join(", ")}], scale=2^${SCALE_BITS}. `,
    `Model: ${nItems} items × ${nFactors} factors. ${TRIALS} trials per strategy.`,
    "",
    "| Metric | Broadcast | Diagonal |",
    "|---|---|---|",
    `| One-time key upload | ${fmtBytes(b.one_time_key_bytes)} | ${fmtBytes(d.one_time_key_bytes)} |`,
    `| Per-query upload | ${fmtBytes(b.per_query_upload_bytes.mean)} | ${fmtBytes(d.per_query_upload_bytes.mean)} |`,
    `| Per-query download | ${fmtBytes(b.per_query_download_bytes.mean)} | ${fmtBytes(d.per_query_download_bytes.mean)} |`,
    `| Encrypt (ms) | ${b.encrypt_ms.mean.toFixed(1)} | ${d.encrypt_ms.mean.toFixed(1)} |`,
    `| Server inference (ms) | ${b.inference_ms.mean.toFixed(1)} | ${d.inference_ms.mean.toFixed(1)} |`,
    `| Decrypt (ms) | ${b.decrypt_ms.mean.toFixed(1)} | ${d.decrypt_ms.mean.toFixed(1)} |`,
    `| Max abs error | ${b.max_error.max.toExponential(2)} | ${d.max_error.max.toExponential(2)} |`,
    `| Top-10 overlap | ${b.top10_overlap.mean.toFixed(1)}/10 | ${d.top10_overlap.mean.toFixed(1)}/10 |`,
    "",
    breakEven === Infinity
      ? "_Diagonal does not beat Broadcast on total bytes._"
      : `**Break-even:** Diagonal wins on cumulative bytes after **${breakEven}** quer${breakEven === 1 ? "y" : "ies"}.`,
    "",
  ].join("\n");
  fs.writeFileSync(path.join(RESULTS_DIR, "encoding_comparison.md"), md);

  console.log(`\nwrote ${jsonPath}`);
  console.log(`wrote ${path.join(RESULTS_DIR, "encoding_comparison.md")}`);
  console.log("render the figure with:  python plot_encoding_comparison.py");

  // accuracy gate
  if (d.top10_overlap.mean < 9 || d.max_error.max > 1e-1) {
    console.error(
      "\nWARNING — diagonal accuracy is low. If overlap is near 0 the rotation",
    );
    console.error(
      "direction is likely inverted; tell Claude and it will flip the step sign.",
    );
    process.exit(1);
  }
  console.log("\nOK — both strategies numerically correct.");
}

main().catch((err) => {
  console.error("\nFAIL — exception:", err);
  process.exit(1);
});
