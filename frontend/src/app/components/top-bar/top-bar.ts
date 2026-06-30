import { Component, inject } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Router, RouterLink, RouterLinkActive } from '@angular/router';

import { UserService } from '../../services/user.service';
import { WatchlistService } from '../../services/watchlist.service';

@Component({
  selector: 'app-top-bar',
  standalone: true,
  imports: [CommonModule, RouterLink, RouterLinkActive],
  templateUrl: './top-bar.html',
  styleUrl: './top-bar.scss',
})
export class TopBarComponent {
  private readonly users = inject(UserService);
  private readonly watchlist = inject(WatchlistService);
  private readonly router = inject(Router);

  readonly profile = this.users.activeProfile;
  readonly watchCount = this.watchlist.items;

  logout(): void {
    this.users.logout();
    this.watchlist.clear();
    this.router.navigate(['/login']);
  }
}
