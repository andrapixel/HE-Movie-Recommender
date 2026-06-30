import { Component, OnInit, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink } from '@angular/router';

import { ApiService } from '../../services/api.service';
import { UserService } from '../../services/user.service';
import { WatchlistService } from '../../services/watchlist.service';
import { SealService } from '../../services/seal.service';
import { ProfileConfig } from '../../shared/types';

@Component({
  selector: 'app-login',
  standalone: true,
  imports: [CommonModule, RouterLink],
  templateUrl: './login.html',
  styleUrl: './login.scss',
})
export class LoginComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);
  private readonly seal = inject(SealService);
  private readonly router = inject(Router);

  readonly profiles = signal<ProfileConfig[]>([]);
  readonly loading = signal(true);
  readonly error = signal<string | null>(null);

  ngOnInit(): void {
    this.api.getConfigs().subscribe({
      next: (resp) => {
        this.profiles.set(resp.configs);
        this.loading.set(false);
      },
      error: (err) => {
        this.error.set(
          err?.error?.detail ??
            err?.message ??
            'Could not reach the server (is uvicorn running on :8000?)',
        );
        this.loading.set(false);
      },
    });
  }

  select(profile: ProfileConfig): void {
    this.users.login(profile);
    this.watchlist.clear();    // fresh session for the new test config

    // Pre-warm the in-browser CKKS key pair so it's ready by the time the
    // user reaches the browse page
    if (profile.privacy_mode === 'ckks_client') {
      this.seal.init().catch(() => {
      });
    }

    this.router.navigate(['/browse']);
  }

  paramSummary(p: ProfileConfig): string {
    if (p.privacy_mode === 'ckks' || p.privacy_mode === 'ckks_client') {
      return `N=${p.poly_modulus_degree}, scale=2^${p.scale_bits}`;
    }
    if (p.privacy_mode === 'dp') {
      return `Laplace noise, ε=${p.dp_epsilon}`;
    }
    return 'no encryption — baseline';
  }
}
