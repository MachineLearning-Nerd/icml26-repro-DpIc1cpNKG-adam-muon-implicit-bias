# Evidence


---
<!-- trackio-cell
{"type": "markdown", "id": "cell_9ec7b787523c", "created_at": "2026-07-22T00:58:46+00:00", "title": "Verification output (last 40 lines)"}
-->
## Verification output (last 40 lines)

```
  momentum SD gap to l2-SVM: 0.0042 (< 0.25)
  -> PASS

==============================================================================
CLAIM 3 (Corollary 3.4): Muon corresponds to spectral-norm normalized SD
==============================================================================
  Muon gap to l2-SVM: 0.0109 (converges to a margin direction)
  -> PASS

==============================================================================
CLAIM 4 (Corollary 3.5): Muon-Signum hybrid exhibits margin maximization
==============================================================================
  Muon-Signum hybrid margin maximization: True
  -> PASS

==============================================================================
CLAIM 5 (Theorem 3.6): Adam -> l_inf-margin maximization direction
==============================================================================
  Adam gap to l_inf-dir: 0.0354; gap to l2-SVM: 0.0045
  Adam prefers l_inf margin (True)
  -> PASS

==============================================================================
CLAIM 6 (Theorem 3.1): soft margin gamma_t increases monotonically under SD
==============================================================================
  fraction of non-decreasing margin steps (2nd half): 0.500 (> 0.7)
  -> FAIL

==============================================================================
VERDICT SUMMARY
==============================================================================
  [PASS] c1_sd_margin
  [PASS] c2_momentum_sd
  [PASS] c3_muon
  [PASS] c4_muon_signum
  [PASS] c5_adam_linf
  [FAIL] c6_monotonic

  5/6 claims verified.
  wrote outputs/verdict.json
```
