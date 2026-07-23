# Claim 5 — Adam without epsilon

## Verdict: BLOCKED

The current-v3 source is Theorem 3.5 (imported judge numbering: Theorem 3.6).
The epsilon-free Adam recurrence uses explicit log scales rather than a hidden
stability constant. A1 was observed over the audited initial interval, and the
infinity-norm KKT reference has stationarity residual \(1.02\times10^{-8}\).

Correct-reference cosine was 0.98018–0.98649, below the fixed 0.995 cutoff.
The old permissive comparison against Euclidean distance is not used.
Confidence is MEDIUM.

Evidence: `evidence/2026-07-23/attempt_3_log_domain/claim_5/`.
