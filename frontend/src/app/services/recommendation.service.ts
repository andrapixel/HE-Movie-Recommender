// Bridges the watchlist + active user + API into a reactive recommendation feed.
// Whenever the watchlist or active user changes, a debounced HE request fires
// and the resulting top-K + metrics become observable signals.
import { Injectable, effect, inject, signal } from '@angular/core';

import { ApiService } from './api.service';
import { UserService } from './user.service';
import { WatchlistService } from './watchlist.service';
import { Recommendation, RecommendMetrics } from '../shared/types';

@Injectable({ providedIn: 'root' })
export class RecommendationService {
  private readonly api = inject(ApiService);
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);

  readonly recommendations = signal<Recommendation[]>([]);
  readonly metrics = signal<RecommendMetrics | null>(null);
  readonly loading = signal(false);
  readonly error = signal<string | null>(null);

  private debounceTimer: number | null = null;

  constructor() {
    // React to changes in the active user OR the watchlist.
    effect(() => {
      const profile = this.users.activeProfile();
      const ids = this.watchlist.ids();
      if (!profile) {
        this.recommendations.set([]);
        this.metrics.set(null);
        return;
      }
      // The 'ckks_client' profile (Faythe) is handled by EncryptedRecommendationService
      if (profile.privacy_mode === 'ckks_client') {
        this.recommendations.set([]);
        this.metrics.set(null);
        this.error.set(null);
        return;
      }
      this.scheduleRefresh(profile.id, ids);
    });
  }

  refresh(): void {
    const profile = this.users.activeProfile();
    if (!profile) return;
    this.fetch(profile.id, this.watchlist.ids());
  }

  private scheduleRefresh(configId: string, watchlist: number[]): void {
    if (this.debounceTimer !== null) {
      window.clearTimeout(this.debounceTimer);
    }
    this.debounceTimer = window.setTimeout(
      () => this.fetch(configId, watchlist),
      150,
    );
  }

  private fetch(configId: string, watchlist: number[]): void {
    this.loading.set(true);
    this.error.set(null);
    // Seed with a sensible MovieLens user so cold-start (empty watchlist) still works.
    const seedUserId = 196;
    this.api.recommend(configId, watchlist, seedUserId, 10).subscribe({
      next: (resp) => {
        this.recommendations.set(resp.recommendations);
        this.metrics.set(resp.metrics);
        this.loading.set(false);
      },
      error: (err) => {
        this.error.set(err?.error?.detail ?? err?.message ?? 'Request failed');
        this.loading.set(false);
      },
    });
  }
}
