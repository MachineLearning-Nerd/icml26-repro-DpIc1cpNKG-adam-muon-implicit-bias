# Claim 6 — soft-margin monotonicity

## Verdict: VERIFIED

The exact current-v3 statement is Appendix Theorem C.9. The checked quantity is
\(\log(1/\mathcal L(\theta))/\|\theta\|_2^3\), not the old hard-margin proxy.
The route began at total exponential loss 0.00505, satisfying the
loss-below-one precondition.

All 500 sampled steps were nondecreasing, from 179.9 to 244.4. The analytic
log-soft-margin derivative stayed positive with minimum +3.424. Reversed
gradient flow produced a negative derivative and was rejected. Confidence is
HIGH.

Evidence: `evidence/2026-07-23/attempt_3_log_domain/claim_6/`.
