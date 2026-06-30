// When 'ckks_client' profile is active, the watchlist
// effect routes through here instead of the FastAPI recommend_watchlist
// endpoint. Watchlist IDs never leave the browser; only ciphertexts go on
// the wire.
//
// Flow on every watchlist change:
//   1. Fetch the public item_factors once (cached).
//   2. Compute user_vec = L2-normalised mean of item_factors[i] for i in
//      watchlist (or seed user fallback when the watchlist is empty).
//   3. Encrypt user_vec via SealService.
//   4. POST { encrypted_dims } to the Node sidecar.
//   5. Decrypt the returned score ciphertext locally.
//   6. Rank, exclude watched items, return top-K.
import { Injectable, computed, effect, inject, signal } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { firstValueFrom } from 'rxjs';

import { SealService } from './seal.service';
import { UserService } from './user.service';
import { WatchlistService } from './watchlist.service';
import { Recommendation, RecommendMetrics } from '../shared/types';

const FASTAPI_URL = 'http://localhost:8000';
const HE_SERVER_URL = 'http://localhost:8001';
const SEED_USER_ID = 196;     // cold-start anchor when the watchlist is empty

interface EncryptedResponse {
  encrypted_scores: string;
  n_items: number;
  inference_ms: number;
}

interface ItemFactorsResponse {
  shape: [number, number];
  data: number[][];
}

@Injectable({ providedIn: 'root' })
export class EncryptedRecommendationService {
  private readonly http = inject(HttpClient);
  private readonly seal = inject(SealService);
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);

  readonly recommendations = signal<Recommendation[]>([]);
  readonly metrics = signal<RecommendMetrics | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);
  readonly bandwidthBytes = signal<{ up: number; down: number } | null>(null);

  // Public model (fetched once when the service first activates).
  private itemFactors: number[][] | null = null;
  private itemTitles: Record<number, { title: string; genres: string[] }> = {};
  private nItems = 0;
  private nFactors = 0;

  // Debounce so rapid watchlist toggles only fire one HE round-trip.
  private debounceTimer: number | null = null;

  /** Whether the currently active profile is the zero-knowledge one. */
  readonly active = computed(() => {
    const p = this.users.activeProfile();
    return p?.privacy_mode === 'ckks_client';
  });

  constructor() {
    effect(() => {
      const active = this.active();
      const ids = this.watchlist.ids();
      if (!active) {
        this.recommendations.set([]);
        this.metrics.set(null);
        this.error.set(null);
        return;
      }
      this.scheduleRefresh(ids);
    });
  }

  private scheduleRefresh(watchlistIds: number[]): void {
    if (this.debounceTimer !== null) {
      window.clearTimeout(this.debounceTimer);
    }
    this.debounceTimer = window.setTimeout(
      () => this.fetch(watchlistIds),
      200,
    );
  }

  private async ensureBootstrapped(): Promise<void> {
    if (!this.seal.ready()) {
      await this.seal.init();
    }
    if (this.itemFactors === null) {
      const resp = await firstValueFrom(
        this.http.get<ItemFactorsResponse>(`${FASTAPI_URL}/item_factors`),
      );
      this.itemFactors = resp.data;
      this.nItems = resp.shape[0];
      this.nFactors = resp.shape[1];
    }
    if (Object.keys(this.itemTitles).length === 0) {
      // Use /catalog (all 1,682 items), not /movies (genre-capped) — the HE
      // path ranks every item, so every item ID needs a title.
      const c = await firstValueFrom(
        this.http.get<{
          items: { id: number; title: string; genres: string[] }[];
        }>(`${FASTAPI_URL}/catalog`),
      );
      const titles: Record<number, { title: string; genres: string[] }> = {};
      for (const it of c.items) {
        titles[it.id] = { title: it.title, genres: it.genres };
      }
      this.itemTitles = titles;
    }
  }

  private buildUserVector(watchlistIds: number[]): number[] {
    const f = this.itemFactors!;
    const n = this.nFactors;
    let acc = new Array<number>(n).fill(0);

    if (watchlistIds.length > 0) {
      let count = 0;
      for (const id of watchlistIds) {
        const row = f[id - 1];
        if (!row) continue;
        for (let j = 0; j < n; j++) acc[j] += row[j];
        count += 1;
      }
      if (count > 0) for (let j = 0; j < n; j++) acc[j] /= count;
    } else {
      // Cold start: seed with a known MovieLens user so the UI isn't empty.
      // This is built from the public item_factors, not from any private data.
      const cold = this.coldStartSeed();
      acc = cold;
    }

    // L2-normalise so dot products live in [-1, 1] and CKKS noise stays small.
    let norm = 0;
    for (let j = 0; j < n; j++) norm += acc[j] * acc[j];
    norm = Math.sqrt(norm);
    if (norm > 0) for (let j = 0; j < n; j++) acc[j] /= norm;
    return acc;
  }

  private coldStartSeed(): number[] {
    // Use the mean of the first 5 item_factors as a neutral starting point.
    // (We could fetch seed user factors from FastAPI but that would leak a
    // small amount of plaintext over the wire)
    const f = this.itemFactors!;
    const n = this.nFactors;
    const acc = new Array<number>(n).fill(0);
    const k = Math.min(5, f.length);
    for (let i = 0; i < k; i++) {
      for (let j = 0; j < n; j++) acc[j] += f[i][j];
    }
    for (let j = 0; j < n; j++) acc[j] /= k;
    return acc;
  }

  refresh(): void {
    if (!this.active()) return;
    this.fetch(this.watchlist.ids());
  }

  private async fetch(watchlistIds: number[]): Promise<void> {
    this.loading.set(true);
    this.error.set(null);
    this.bandwidthBytes.set(null);

    try {
      await this.ensureBootstrapped();
      const userVec = this.buildUserVector(watchlistIds);

      const tEnc0 = performance.now();
      const encryptedDims = this.seal.encryptUserVector(userVec, this.nItems);
      const tEnc1 = performance.now();

      const uploadBytes = encryptedDims.reduce((s, b) => s + b.length, 0);

      const resp = await firstValueFrom(
        this.http.post<EncryptedResponse>(
          `${HE_SERVER_URL}/recommend_encrypted`,
          { encrypted_dims: encryptedDims },
        ),
      );

      const downloadBytes = resp.encrypted_scores.length;

      const tDec0 = performance.now();
      const scores = this.seal.decryptScores(resp.encrypted_scores, this.nItems);
      const tDec1 = performance.now();

      const watched = new Set(watchlistIds);
      const ranked: Array<{ id: number; score: number }> = [];
      for (let i = 0; i < scores.length; i++) {
        const id = i + 1;
        if (watched.has(id)) continue;
        ranked.push({ id, score: scores[i] });
      }
      ranked.sort((a, b) => b.score - a.score);
      const top = ranked.slice(0, 10);

      this.recommendations.set(
        top.map((r, rank) => ({
          rank: rank + 1,
          item_id: r.id,
          title: this.itemTitles[r.id]?.title ?? `item_${r.id}`,
          genres: this.itemTitles[r.id]?.genres ?? [],
          score: r.score,
        })),
      );

      this.metrics.set({
        encrypt_seconds: (tEnc1 - tEnc0) / 1000,
        inference_seconds: resp.inference_ms / 1000,
        total_seconds: (tEnc1 - tEnc0 + resp.inference_ms + (tDec1 - tDec0)) / 1000,
        items_scored: resp.n_items,
        watchlist_size: watchlistIds.length,
      });

      this.bandwidthBytes.set({ up: uploadBytes, down: downloadBytes });
    } catch (err: any) {
      this.error.set(err?.message ?? String(err));
    } finally {
      this.loading.set(false);
    }
  }
}
