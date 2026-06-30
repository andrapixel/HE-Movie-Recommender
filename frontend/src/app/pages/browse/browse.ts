import { Component, OnInit, computed, inject, signal } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router } from '@angular/router';

import { ApiService } from '../../services/api.service';
import { UserService } from '../../services/user.service';
import { WatchlistService } from '../../services/watchlist.service';
import { ForYouComponent } from '../../components/for-you/for-you';
import { Movie, MoviesResponse } from '../../shared/types';

@Component({
  selector: 'app-browse',
  standalone: true,
  imports: [CommonModule, ForYouComponent],
  templateUrl: './browse.html',
  styleUrl: './browse.scss',
})
export class BrowseComponent implements OnInit {
  private readonly api = inject(ApiService);
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);
  private readonly router = inject(Router);

  readonly data = signal<MoviesResponse | null>(null);
  readonly loading = signal(true);
  readonly error = signal<string | null>(null);
  readonly activeGenre = signal<string | null>(null);
  readonly query = signal<string>('');

  readonly visibleGenres = computed<string[]>(() => {
    const d = this.data();
    if (!d) return [];
    const active = this.activeGenre();
    return active ? [active] : d.genres;
  });

  ngOnInit(): void {
    if (!this.users.activeProfile()) {
      this.router.navigate(['/login']);
      return;
    }
    this.api.getMovies().subscribe({
      next: (resp) => {
        this.data.set(resp);
        this.loading.set(false);
      },
      error: (err) => {
        this.error.set(err?.error?.detail ?? err?.message ?? 'Could not load movies');
        this.loading.set(false);
      },
    });
  }

  moviesFor(genre: string): Movie[] {
    const all = this.data()?.movies_by_genre[genre] ?? [];
    const q = this.query().trim().toLowerCase();
    if (!q) return all;
    return all.filter((m) => m.title.toLowerCase().includes(q));
  }

  setGenre(g: string | null): void {
    this.activeGenre.set(g);
  }

  isWatched(id: number): boolean {
    return this.watchlist.has(id);
  }

  toggle(movie: Movie): void {
    if (this.watchlist.has(movie.id)) {
      this.watchlist.remove(movie.id);
    } else {
      this.watchlist.add(movie);
    }
  }
}
