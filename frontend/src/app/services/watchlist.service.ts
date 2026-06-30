import { Injectable, computed, signal } from '@angular/core';

import { Movie } from '../shared/types';

const STORAGE_KEY = 'he-rec.watchlist';

@Injectable({ providedIn: 'root' })
export class WatchlistService {
  private readonly _items = signal<Movie[]>([]);
  readonly items = this._items.asReadonly();
  readonly ids = computed(() => this._items().map((m) => m.id));

  constructor() {
    try {
      const raw = sessionStorage.getItem(STORAGE_KEY);
      if (raw) this._items.set(JSON.parse(raw));
    } catch {}
  }

  has(id: number): boolean {
    return this._items().some((m) => m.id === id);
  }

  add(movie: Movie): void {
    if (this.has(movie.id)) return;
    this._items.update((arr) => [...arr, movie]);
    this.persist();
  }

  remove(id: number): void {
    this._items.update((arr) => arr.filter((m) => m.id !== id));
    this.persist();
  }

  clear(): void {
    this._items.set([]);
    this.persist();
  }

  private persist(): void {
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(this._items()));
    } catch {}
  }
}
