/*
 * verify.js — standalone correctness check for the CKKS pipeline.
 *
 * Reproduces, in one process, the exact operations split across the browser
 * (SealService) and the Node sidecar (server.js):
 *
 *   [browser]  generate keys, encrypt user vector as broadcast ciphertexts
 *   [wire]     serialise -> base64 -> deserialise
 *   [server]   homomorphic dot product against plaintext item factors
 *   [wire]     serialise -> base64 -> deserialise
 *   [browser]  decrypt, decode, read scores
 *
 * Then compares the decrypted scores against a plain numeric dot product.
 * Run with:  node verify.js
 *
 * Exit code 0 = pipeline correct, 1 = error too large / failure.
 */

const SEAL = require("node-seal");

const POLY_MODULUS_DEGREE = 8192;
const COEFF_MOD_BIT_SIZES = [60, 40, 40, 60];
const SCALE_BITS = 40;

const N_ITEMS = 120;       // small synthetic catalogue
const N_FACTORS = 20;      // matches the trained model
const TOLERANCE = 1e-2;    // CKKS is approximate; ranking only needs coarse precision

function randMatrix(rows, cols) {
  const m = [];
  for (let i = 0; i < rows; i++) {
    const row = [];
    for (let j = 0; j < cols; j++) row.push(Math.random());
    m.push(row);
  }
  return m;
}

function l2normalise(vec) {
  let n = 0;
  for (const v of vec) n += v * v;
  n = Math.sqrt(n);
  return n > 0 ? vec.map((v) => v / n) : vec;
}

function plaintextScores(userVec, itemFactors) {
  return itemFactors.map((row) => {
    let s = 0;
    for (let j = 0; j < row.length; j++) s += row[j] * userVec[j];
    return s;
  });
}

async function main() {
  console.log("CKKS pipeline verification");
  console.log("==========================");
  console.log(
    `params: N=${POLY_MODULUS_DEGREE}, coeff=[${COEFF_MOD_BIT_SIZES}], scale=2^${SCALE_BITS}`,
  );

  const seal = await SEAL();
  const scale = Math.pow(2, SCALE_BITS);

  // ── shared context (the params travel client -> server) ──────────────────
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
    console.error("FAIL: encryption parameters not valid");
    process.exit(1);
  }
  const encoder = seal.CKKSEncoder(context);
  console.log(`slot count: ${encoder.slotCount}\n`);

  // ── synthetic data ───────────────────────────────────────────────────────
  const itemFactors = randMatrix(N_ITEMS, N_FACTORS);
  const userVec = l2normalise(
    Array.from({ length: N_FACTORS }, () => Math.random()),
  );
  const expected = plaintextScores(userVec, itemFactors);

  // ── [browser] generate keys + encrypt ────────────────────────────────────
  const keyGen = seal.KeyGenerator(context);
  const secretKey = keyGen.secretKey();
  const publicKey = keyGen.createPublicKey();
  const encryptor = seal.Encryptor(context, publicKey);
  const decryptor = seal.Decryptor(context, secretKey);

  const encDimsB64 = [];
  for (let j = 0; j < N_FACTORS; j++) {
    const broadcast = new Float64Array(encoder.slotCount);
    for (let i = 0; i < N_ITEMS; i++) broadcast[i] = userVec[j];
    const plain = seal.PlainText();
    encoder.encode(broadcast, scale, plain);
    const cipher = seal.CipherText();
    encryptor.encrypt(plain, cipher);
    encDimsB64.push(cipher.save());        // base64 — this is what crosses the wire
    plain.delete();
    cipher.delete();
  }
  const uploadBytes = encDimsB64.reduce((s, b) => s + b.length, 0);
  console.log(
    `[browser] encrypted ${N_FACTORS} dims -> ${(uploadBytes / 1024).toFixed(1)} KB on the wire`,
  );

  // ── [server] homomorphic dot product (no secret key in scope) ────────────
  const evaluator = seal.Evaluator(context);
  let scores = null;
  for (let j = 0; j < N_FACTORS; j++) {
    const col = new Float64Array(encoder.slotCount);
    for (let i = 0; i < N_ITEMS; i++) col[i] = itemFactors[i][j];
    const plainCol = seal.PlainText();
    encoder.encode(col, scale, plainCol);

    const encJ = seal.CipherText();
    encJ.load(context, encDimsB64[j]);     // deserialise from the wire

    const product = seal.CipherText();
    evaluator.multiplyPlain(encJ, plainCol, product);
    // node-seal has no *Inplace methods — alias source and destination.
    evaluator.rescaleToNext(product, product);
    // All 20 products are rescaled by the same prime, so their scales match
    // bit-for-bit and addition needs no manual setScale.

    if (scores === null) {
      scores = product;
    } else {
      evaluator.add(scores, product, scores);
      product.delete();
    }
    encJ.delete();
    plainCol.delete();
  }
  const scoresB64 = scores.save();
  console.log(
    `[server]  computed encrypted scores -> ${(scoresB64.length / 1024).toFixed(1)} KB on the wire`,
  );

  // ── [browser] decrypt + decode ───────────────────────────────────────────
  const scoresCipher = seal.CipherText();
  scoresCipher.load(context, scoresB64);
  const decPlain = seal.PlainText();
  decryptor.decrypt(scoresCipher, decPlain);
  const decoded = encoder.decode(decPlain);

  // ── compare ──────────────────────────────────────────────────────────────
  let maxErr = 0;
  for (let i = 0; i < N_ITEMS; i++) {
    maxErr = Math.max(maxErr, Math.abs(decoded[i] - expected[i]));
  }

  // ranking agreement — what actually matters for recommendation
  const idx = (arr) =>
    arr
      .map((v, i) => [v, i])
      .sort((a, b) => b[0] - a[0])
      .map((p) => p[1]);
  const plainTop10 = idx(expected).slice(0, 10);
  const heTop10 = idx(Array.from(decoded).slice(0, N_ITEMS)).slice(0, 10);
  const overlap = plainTop10.filter((i) => heTop10.includes(i)).length;

  console.log("");
  console.log(`max abs error (scores) : ${maxErr.toExponential(3)}`);
  console.log(`top-10 overlap         : ${overlap}/10`);
  console.log("");

  // maxErr is the real numerical gate; overlap is a coarse sanity check
  // (random test data can put two scores within CKKS noise of each other).
  if (maxErr < TOLERANCE && overlap >= 9) {
    console.log("PASS — pipeline is numerically correct.");
    process.exit(0);
  } else {
    console.error("FAIL — error above tolerance or ranking diverged badly.");
    process.exit(1);
  }
}

main().catch((err) => {
  console.error("FAIL — exception:", err);
  process.exit(1);
});
