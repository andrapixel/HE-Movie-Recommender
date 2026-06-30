// Shared types between the Angular app and the FastAPI backend.

export interface Movie {
  id: number;
  title: string;
  genres: string[];
}

export interface MoviesResponse {
  genres: string[];
  movies_by_genre: Record<string, Movie[]>;
}

export type PrivacyMode = 'ckks' | 'plain' | 'dp' | 'ckks_client';

export interface ProfileConfig {
  id: string;
  display_name: string;
  tagline: string;
  privacy_mode: PrivacyMode;
  poly_modulus_degree: number | null;
  coeff_mod_bit_sizes: number[] | null;
  scale_bits: number | null;
  dp_epsilon: number | null;
  color: string;
}

export interface ConfigsResponse {
  configs: ProfileConfig[];
}

export interface Recommendation {
  rank: number;
  item_id: number;
  title: string;
  genres: string[];
  score: number;
}

export interface RecommendMetrics {
  encrypt_seconds: number;
  inference_seconds: number;
  total_seconds: number;
  items_scored: number;
  watchlist_size: number;
}

export interface RecommendResponse {
  config: { id: string; display_name: string; privacy_mode: PrivacyMode };
  recommendations: Recommendation[];
  metrics: RecommendMetrics;
}
