import { Routes } from '@angular/router';

import { LoginComponent } from './pages/login/login';
import { BrowseComponent } from './pages/browse/browse';
import { WatchlistComponent } from './pages/watchlist/watchlist';
import { Recommender } from './recommender/recommender';

export const routes: Routes = [
  { path: '', pathMatch: 'full', redirectTo: 'login' },
  { path: 'login', component: LoginComponent },
  { path: 'browse', component: BrowseComponent },
  { path: 'watchlist', component: WatchlistComponent },
  { path: 'demo', component: Recommender },     // keep the original pipeline demo
  { path: '**', redirectTo: 'login' },
];
