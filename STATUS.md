# Reproduction status

Updated during repository cleanup on 2026-08-14.

| Item | Status |
| --- | --- |
| Paper association | Confirmed: arXiv `2602.16340v3`, OpenReview `DpIc1cpNKG` |
| Authors | Eitan Gronich; Gal Vardi |
| Evidence release | Contracts, independent checkers, negative controls, source pins, and publication-file checks passed |
| Claims 1, 2, 5 | `BLOCKED` as universal asymptotic conclusions; finite evidence is retained but not over-promoted |
| Claims 3, 4, 6 | `VERIFIED_SCOPED` within the exact algebraic/trajectory contracts |
| Live judge | Latest recorded score `5/12`; candidate revision `23779315...` is awaiting evaluation |
| Strict publication gate | `NOT_READY` |
| Compute | Local CPU only; accepted route took about 13 minutes; no GPU or Hugging Face compute |

## Known limitations and deviations

- A finite trajectory cannot prove a theorem quantified over all admissible
  trajectories and limit points. This is why Claims 1, 2, and 5 remain blocked.
- The strongest route uses a smooth degree-3 cubic neuron with 2,048 dense
  constraints and 64 parameters to make independent KKT references possible;
  it is a theorem-domain audit, not the paper's full MNIST model.
- The paper does not disclose the MNIST hidden width, preprocessing details,
  or exact subset. The retained width-8, three-seed feasibility route did not
  separate and is not presented as a reproduction success.
- Claim 2 remains below the fixed `0.995` reference-cosine threshold; Claim 5
  remains below it as well. No threshold was relaxed after those results.
- The audit checks the reported optimizer identities and a scoped soft-margin
  trajectory, not pixel equality, ten-seed statistical reconstruction, or the
  full CIFAR10 experiment.
- The old root `outputs/` files recorded an earlier five-of-six proxy and a
  failing soft-margin check. They were generic stale outputs, not the
  source-pinned evidence release, and were removed; see `outputs/README.md`.
