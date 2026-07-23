# 2026-07-23 claim-by-claim campaign

This additive campaign preserves every page from the judged Space revision
`04a010ccd9813fc12c5a8bea933d04c788f72417`. The previous judge score remains
**5/12**; the numbers below are evidence verdicts and forecasts, not judge
points.

## Strongest evidence

![Correct KKT-direction alignment](../../reports/implicit-bias-reproduction/images/headline-kkt-alignment.svg)

| Claim | Verdict | Evidence |
|---|---|---|
| 1. Normalized SD | BLOCKED | Instantiated KKT check passes at cosine 0.9983–0.9987, but finite runs do not prove the universal theorem |
| 2. Momentum SD | BLOCKED | Cosine 0.9890–0.9912, below the fixed 0.995 cutoff |
| 3. Matrix Muon | VERIFIED | Genuine matrix polar/nuclear identity, error ≤3.6×10⁻¹⁵ |
| 4. Muon–Signum | VERIFIED | Separate matrix-polar/vector-sign product-norm identity |
| 5. Adam ε=0 | BLOCKED | Cosine 0.9802–0.9865; A1 observed |
| 6. Soft margin | VERIFIED | 500/500 nondecreasing steps; minimum analytic log-derivative +3.424 |

The conservative projected score is 8–9/12, with 9/12 the best-supported
possibility. Only the live judge can change the score.

The full illustrated article is stored at
`reports/implicit-bias-reproduction/report.md`; exact machine-readable evidence
is stored at `evidence/2026-07-23/`.
