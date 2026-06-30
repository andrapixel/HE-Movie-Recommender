import { Component, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { FormsModule } from '@angular/forms';
import { HttpClient } from '@angular/common/http';

interface UserOption {
  id: number;
  label: string;
}

interface Recommendation {
  rank: number;
  item_id: number;
  title: string;
  score: number;
}

interface RecommendResponse {
  recommendations: Recommendation[];
  encrypted_inference_time_seconds: number;
  num_items_scored: number;
}

@Component({
  selector: 'app-recommender',
  standalone: true,
  imports: [CommonModule, FormsModule],
  templateUrl: './recommender.html',
  styleUrl: './recommender.scss',
})
export class Recommender {
  private readonly http = inject(HttpClient);

  readonly users: UserOption[] = [
    { id: 196, label: 'User 196 (action fan)' },
    { id: 22,  label: 'User 22 (sci-fi enthusiast)' },
    { id: 244, label: 'User 244 (classic cinema)' },
    { id: 305, label: 'User 305 (comedy lover)' },
    { id: 90,  label: 'User 90 (drama / indie)' },
    { id: 13,  label: 'User 13 (thriller seeker)' },
    { id: 405, label: 'User 405 (eclectic taste)' },
    { id: 655, label: 'User 655 (family films)' },
    { id: 276, label: 'User 276 (animation fan)' },
    { id: 450, label: 'User 450 (romance / drama)' },
  ];

  selectedUserId = 196;

  results = signal<Recommendation[]>([]);
  inferenceTime = signal<number | null>(null);
  loading = signal(false);
  error = signal<string | null>(null);

  activeStep = signal(0);
  private stepTimers: number[] = [];

  readonly steps = [
    'User vector',
    'ENCRYPT',
    'Ciphertext',
    'SERVER',
    'Encrypted scores',
    'DECRYPT',
    'Top-10',
  ];

  getRecommendations(): void {
    this.loading.set(true);
    this.error.set(null);
    this.results.set([]);
    this.inferenceTime.set(null);
    this.startStepAnimation();

    this.http
      .post<RecommendResponse>(
        `http://localhost:8000/recommend?user_id=${this.selectedUserId}`,
        {},
      )
      .subscribe({
        next: (resp) => {
          this.results.set(resp.recommendations ?? []);
          this.inferenceTime.set(resp.encrypted_inference_time_seconds);
          this.completeStepAnimation();
          this.loading.set(false);
        },
        error: (err) => {
          this.error.set(
            err?.error?.detail ?? err?.message ?? 'Request failed',
          );
          this.clearStepTimers();
          this.activeStep.set(0);
          this.loading.set(false);
        },
      });
  }

  private startStepAnimation(): void {
    this.clearStepTimers();
    this.activeStep.set(1);
    for (let i = 2; i < this.steps.length; i++) {
      const timer = window.setTimeout(() => this.activeStep.set(i), (i - 1) * 350);
      this.stepTimers.push(timer);
    }
  }

  private completeStepAnimation(): void {
    this.clearStepTimers();
    this.activeStep.set(this.steps.length);
  }

  private clearStepTimers(): void {
    this.stepTimers.forEach((t) => window.clearTimeout(t));
    this.stepTimers = [];
  }

  scoreWidth(score: number): string {
    const max = Math.max(...this.results().map((r) => r.score), 0.0001);
    return `${Math.max(4, (score / max) * 100)}%`;
  }
}
