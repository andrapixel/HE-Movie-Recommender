import { Component, computed, inject } from '@angular/core';
import { CommonModule } from '@angular/common';

import { RecommendationService } from '../../services/recommendation.service';
import { EncryptedRecommendationService } from '../../services/encrypted-recommendation.service';
import { SealService } from '../../services/seal.service';
import { UserService } from '../../services/user.service';

@Component({
  selector: 'app-for-you',
  standalone: true,
  imports: [CommonModule],
  templateUrl: './for-you.html',
  styleUrl: './for-you.scss',
})
export class ForYouComponent {
  private readonly plainRec = inject(RecommendationService);
  private readonly encRec = inject(EncryptedRecommendationService);
  private readonly seal = inject(SealService);
  private readonly users = inject(UserService);

  readonly profile = this.users.activeProfile;

  /** True when the active profile is the genuinely zero-knowledge one. */
  readonly isEncrypted = computed(
    () => this.users.activeProfile()?.privacy_mode === 'ckks_client',
  );

  // Source signals picked by which path is active.
  readonly results = computed(() =>
    this.isEncrypted() ? this.encRec.recommendations() : this.plainRec.recommendations(),
  );
  readonly metrics = computed(() =>
    this.isEncrypted() ? this.encRec.metrics() : this.plainRec.metrics(),
  );
  readonly loading = computed(() =>
    this.isEncrypted() ? this.encRec.loading() : this.plainRec.loading(),
  );
  readonly error = computed(() =>
    this.isEncrypted() ? this.encRec.error() : this.plainRec.error(),
  );

  // HE-specific extras.
  readonly keyGenerating = this.seal.initialising;
  readonly bandwidth = this.encRec.bandwidthBytes;

  scoreWidth(score: number): string {
    const all = this.results();
    const max = Math.max(...all.map((r) => Math.abs(r.score)), 0.0001);
    return `${Math.max(4, (Math.abs(score) / max) * 100)}%`;
  }

  formatBytes(n: number): string {
    if (n < 1024) return `${n} B`;
    if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
    return `${(n / 1024 / 1024).toFixed(2)} MB`;
  }
}
