import { Component, OnInit, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router } from '@angular/router';

import { UserService } from '../../services/user.service';
import { WatchlistService } from '../../services/watchlist.service';
import { ForYouComponent } from '../../components/for-you/for-you';
import { Movie } from '../../shared/types';

@Component({
  selector: 'app-watchlist',
  standalone: true,
  imports: [CommonModule, ForYouComponent],
  templateUrl: './watchlist.html',
  styleUrl: './watchlist.scss',
})
export class WatchlistComponent implements OnInit {
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);
  private readonly router = inject(Router);

  readonly items = this.watchlist.items;

  ngOnInit(): void {
    if (!this.users.activeProfile()) {
      this.router.navigate(['/login']);
    }
  }

  remove(m: Movie): void {
    this.watchlist.remove(m.id);
  }

  clear(): void {
    this.watchlist.clear();
  }

  goBrowse(): void {
    this.router.navigate(['/browse']);
  }
}
