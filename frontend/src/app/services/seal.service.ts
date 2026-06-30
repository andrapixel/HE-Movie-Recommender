// SealService — client-side CKKS using node-seal.
//
// Holds the user's secret key in memory for the session. The key is never
// serialised, persisted, or sent anywhere. Encryption and decryption both
// happen inside the browser; the server only sees ciphertexts.
//
// CKKS parameters mirror Faythe's profile (poly_modulus_degree = 8192,
// coeff_mod_bit_sizes = [60,40,40,60], scale = 2^40), which match the Node
// sidecar's parameters so deserialisation works on both ends.
import { Injectable, signal } from '@angular/core';
// node-seal is loaded with a dynamic import() inside init() so the ~2 MB
// WASM bundle becomes a lazy chunk — it only downloads when a zero-knowledge
// profile is selected, keeping the initial app bundle small.

const POLY_MODULUS_DEGREE = 8192;
const COEFF_MOD_BIT_SIZES = [60, 40, 40, 60];
const SCALE_BITS = 40;

@Injectable({ providedIn: 'root' })
export class SealService {
  // Public readiness signal so the UI can render a "preparing keys…" state.
  readonly ready = signal(false);
  readonly initialising = signal(false);
  readonly lastError = signal<string | null>(null);

  // node-seal handles; populated by init().
  private seal: any = null;
  private context: any = null;
  private encoder: any = null;
  private encryptor: any = null;
  private decryptor: any = null;
  private publicKey: any = null;
  private secretKey: any = null;
  private scale: number = Math.pow(2, SCALE_BITS);
  private slotCount: number = 0;

  private initPromise: Promise<void> | null = null;

  /** Initialise WASM + parameters + keypair. Idempotent. */
  init(): Promise<void> {
    if (this.ready()) return Promise.resolve();
    if (this.initPromise) return this.initPromise;

    this.initialising.set(true);
    this.lastError.set(null);

    this.initPromise = (async () => {
      try {
        // Lazy chunk: downloads node-seal + WASM only now.
        const SEAL = (await import('node-seal')).default;
        this.seal = await SEAL();

        const parms = this.seal.EncryptionParameters(this.seal.SchemeType.ckks);
        parms.setPolyModulusDegree(POLY_MODULUS_DEGREE);
        parms.setCoeffModulus(
          this.seal.CoeffModulus.Create(
            POLY_MODULUS_DEGREE,
            Int32Array.from(COEFF_MOD_BIT_SIZES),
          ),
        );

        this.context = this.seal.Context(parms, true, this.seal.SecurityLevel.tc128);
        if (!this.context.parametersSet()) {
          throw new Error('CKKS parameters invalid — node-seal rejected them');
        }

        const keyGen = this.seal.KeyGenerator(this.context);
        this.secretKey = keyGen.secretKey();
        this.publicKey = keyGen.createPublicKey();

        this.encoder = this.seal.CKKSEncoder(this.context);
        this.encryptor = this.seal.Encryptor(this.context, this.publicKey);
        this.decryptor = this.seal.Decryptor(this.context, this.secretKey);
        this.slotCount = this.encoder.slotCount;

        this.ready.set(true);
      } catch (err: any) {
        this.lastError.set(err?.message ?? String(err));
        throw err;
      } finally {
        this.initialising.set(false);
      }
    })();

    return this.initPromise;
  }

  /** Encrypt each component of `userVec` as a broadcast ciphertext of length
   * `nItems` (padded with zeros up to slotCount). Returns one base64 string
   * per dimension, ready for transport. */
  encryptUserVector(userVec: number[], nItems: number): string[] {
    if (!this.ready()) throw new Error('SealService not initialised');
    if (nItems > this.slotCount) {
      throw new Error(
        `n_items=${nItems} exceeds CKKS slot count ${this.slotCount}; increase poly_modulus_degree`,
      );
    }

    const out: string[] = [];
    for (const u of userVec) {
      const broadcast = new Float64Array(this.slotCount);
      for (let i = 0; i < nItems; i++) broadcast[i] = u;

      const plain = this.seal.PlainText();
      this.encoder.encode(broadcast, this.scale, plain);

      const cipher = this.seal.CipherText();
      this.encryptor.encrypt(plain, cipher);
      out.push(cipher.save());        // base64 of native SEAL serialisation

      plain.delete();
      cipher.delete();
    }
    return out;
  }

  /** Decrypt a serialised score ciphertext back into the first n_items slots. */
  decryptScores(b64: string, nItems: number): number[] {
    if (!this.ready()) throw new Error('SealService not initialised');

    const cipher = this.seal.CipherText();
    cipher.load(this.context, b64);

    const plain = this.seal.PlainText();
    this.decryptor.decrypt(cipher, plain);

    const decoded = this.encoder.decode(plain) as Float64Array;
    const scores: number[] = new Array(nItems);
    for (let i = 0; i < nItems; i++) scores[i] = decoded[i];

    cipher.delete();
    plain.delete();
    return scores;
  }

  /** A handful of diagnostic numbers the UI can display. */
  diagnostics() {
    return {
      polyModulusDegree: POLY_MODULUS_DEGREE,
      coeffModBitSizes: COEFF_MOD_BIT_SIZES,
      scaleBits: SCALE_BITS,
      slotCount: this.slotCount,
      ready: this.ready(),
    };
  }
}
