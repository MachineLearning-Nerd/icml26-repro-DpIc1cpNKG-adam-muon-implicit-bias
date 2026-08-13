# Branch audit and cleanup map

Before cleanup, the repository used `master` as its default branch and
`orx/*` for the experiment tree. All five experiment tips were ancestors of
the old publication tip, so the cleanup retains each line under a readable
name without inventing new scientific history.

Tip hashes below are the pre-cleanup remote hashes. Commit identity
normalization changes commit IDs while preserving contents and ancestry.

| Previous branch | Clean branch | Pre-cleanup tip | Relationship | Role |
| --- | --- | --- | --- | --- |
| `master` | `main` | `46b637b7d2d5c757a7811cb91f51ff4e8cee51d3` | publication surface | Current README, report, release state, and evidence package. |
| `orx/cumulative-release-evidence-package` | `release/verified-evidence-package` | `46b637b7d2d5c757a7811cb91f51ff4e8cee51d3` | ancestor-of-master / same tip | Cumulative release files, report, notebook, and publication manifests. |
| `orx/log-domain-asymptotic-optimizer-continuation` | `research/log-domain-optimizer` | `bca7b383c83347c030dc5ed769ef88fa013f21da` | ancestor-of-master | Winning underflow-free continuation and strongest claim evidence. |
| `orx/nonlinear-cubic-network-with-independent-kkt-ref` | `research/cubic-kkt-references` | `be40f402e21433e1795996fbf4a9e3d8c010ab01` | ancestor-of-master | Smooth cubic theorem-domain route with independent ℓ₂/ℓ∞ KKT references. |
| `orx/paper-scale-mnist-harness-3-seed-feasibility` | `research/paper-scale-mnist-feasibility` | `7388d5c22ff62979f28ee328e4c87363d6ea0292` | ancestor-of-master | Paper-facing MNIST capacity and assumption feasibility audit. |
| `orx/validated-5-of-12-judged-baseline` | `research/validated-5-of-12-baseline` | `84a6e4e79e2626d62853ed0aa5bfdac6451d1b4d` | ancestor-of-master | Frozen baseline that reproduced the earlier 5/12 judge state. |

## Rename policy

The target repository is
[MachineLearning-Nerd/icml26-adam-muon-implicit-bias](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias).
After publication, remote verification must show `main` as default, six final
branches under the clean names, no `master`, and no `orx/*` refs.
