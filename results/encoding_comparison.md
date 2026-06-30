# Encoding-strategy comparison — Broadcast vs Diagonal

Generated 2026-05-20T20:34:15.171Z

CKKS params: N=8192, coeff=[60, 40, 40, 60], scale=2^40. 
Model: 1682 items × 20 factors. 20 trials per strategy.

| Metric | Broadcast | Diagonal |
|---|---|---|
| One-time key upload | 0 B | 33.87 MB |
| Per-query upload | 8.50 MB | 435.2 KB |
| Per-query download | 306.4 KB | 306.4 KB |
| Encrypt (ms) | 248.6 | 13.8 |
| Server inference (ms) | 132.0 | 199.8 |
| Decrypt (ms) | 4.3 | 4.5 |
| Max abs error | 3.88e-8 | 2.97e-7 |
| Top-10 overlap | 9.8/10 | 9.8/10 |

**Break-even:** Diagonal wins on cumulative bytes after **5** queries.
