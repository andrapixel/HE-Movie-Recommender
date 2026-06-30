import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';

import {
  ConfigsResponse,
  MoviesResponse,
  RecommendResponse,
} from '../shared/types';

const BASE_URL = 'http://localhost:8000';

@Injectable({ providedIn: 'root' })
export class ApiService {
  private readonly http = inject(HttpClient);

  getConfigs(): Observable<ConfigsResponse> {
    return this.http.get<ConfigsResponse>(`${BASE_URL}/configs`);
  }

  getMovies(): Observable<MoviesResponse> {
    return this.http.get<MoviesResponse>(`${BASE_URL}/movies`);
  }

  recommend(
    configId: string,
    watchlist: number[],
    seedUserId?: number,
    topK: number = 10,
  ): Observable<RecommendResponse> {
    return this.http.post<RecommendResponse>(
      `${BASE_URL}/recommend_watchlist`,
      {
        config_id: configId,
        watchlist,
        seed_user_id: seedUserId ?? null,
        top_k: topK,
      },
    );
  }
}
