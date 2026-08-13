# ICML 2026 — Implicit Bias of Adam and Muon

[![Open in Molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/blob/main/notebooks/implicit_bias_reproduction.py)

This repository is an independent, claim-by-claim reproduction audit of
[*The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks*](https://arxiv.org/abs/2602.16340v3).
It checks the paper's normalized steepest-descent, momentum, Muon,
Muon–Signum, Adam, and soft-margin claims while keeping finite evidence
separate from universal asymptotic conclusions.

## Current status

The evidence release passed its internal contracts, independent checkers,
negative controls, source checks, and publication-file validation. The
candidate evidence package is published at Hugging Face revision
[`23779315`](https://huggingface.co/spaces/DineshAI/DpIc1cpNKG/commit/23779315b16f0237884d86130960c2fa6e3f0957)
and is awaiting a new judge evaluation. The latest recorded live score is
**5/12**; no score increase is claimed for the candidate revision.

| Claim | Current paper anchor | Status | What the evidence supports |
| --- | --- | --- | --- |
| 1 | Theorem 3.1 — normalized steepest descent | `BLOCKED` | A smooth cubic instantiation aligns with an independently solved ℓ₂ KKT reference across three seeds, but finite trajectories do not prove the universal asymptotic theorem. |
| 2 | Theorem 3.2 — momentum steepest descent | `BLOCKED` | The same theorem-domain route reaches cosine `0.9890–0.9912` against the ℓ₂ reference, below the fixed `0.995` acceptance threshold. |
| 3 | Corollary 3.3 — matrix Muon | `VERIFIED_SCOPED` | Five rectangular or rank-deficient matrix cases satisfy the spectral/nuclear polar identity to at most `3.6×10⁻¹⁵` error. |
| 4 | Corollary 3.4 — Muon–Signum | `VERIFIED_SCOPED` | Five matrix-plus-vector cases satisfy the product max-norm identity; the elementwise matrix-sign update is rejected as infeasible. |
| 5 | Theorem 3.5 — Adam without a stability constant | `BLOCKED` | The epsilon-free Adam route reaches cosine `0.9802–0.9865` against the independently solved ℓ∞ reference, so the finite contract is not promoted to a theorem proof. |
| 6 | Appendix Theorem C.9 — soft-margin monotonicity | `VERIFIED_SCOPED` | The loss-below-one route has `500/500` nondecreasing sampled steps and minimum analytic log-soft-margin derivative `+3.424`; reversed flow fails. |

Overall status: **three scoped identities/trajectory properties are supported;
three universal asymptotic claims remain blocked**. The evidence-release gate
is **passed**. The strict paper-level publication gate is **not ready** because
finite experiments cannot establish Claims 1, 2, or 5 and a new live judge
evaluation is still pending.

These are audit verdicts, not author verdicts. `VERIFIED_SCOPED` means that the
declared finite or algebraic contract and its controls pass within the stated
scope; it does not replace the paper's proof or establish every quantifier.

## Paper

- **Title:** *The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks*
- **Authors:** Eitan Gronich and Gal Vardi
- **Paper:** [arXiv:2602.16340v3](https://arxiv.org/abs/2602.16340v3)
- **HTML source:** [arXiv HTML v3](https://arxiv.org/html/2602.16340v3)
- **OpenReview identifier:** [`DpIc1cpNKG`](https://openreview.net/forum?id=DpIc1cpNKG)
- **DOI:** [10.48550/arXiv.2602.16340](https://doi.org/10.48550/arXiv.2602.16340)
- **Evidence logbook:** [DineshAI/DpIc1cpNKG](https://huggingface.co/spaces/DineshAI/DpIc1cpNKG)
- **Source pin:** [SOURCE_MANIFEST.md](SOURCE_MANIFEST.md)

The paper studies implicit bias in smooth homogeneous models. Its main claims
connect optimizer geometry with KKT points of norm-dependent margin problems:
Muon uses a max-spectral geometry, Muon–Signum uses a product max norm, and
epsilon-free Adam targets an ℓ∞ margin. The paper also proves normalized
steepest descent soft-margin monotonicity and reports MNIST/CIFAR experiments.

## Claim-to-evidence map

All accepted experiment nodes use the fixed entrypoint
[`repro/src/verify_ib.py`](repro/src/verify_ib.py), which calls
[`repro/src/cubic_kkt.py::main`](repro/src/cubic_kkt.py). The evidence path for
the strongest route is
`.openresearch/artifacts/routes/attempt_3_log_domain/`.

| Claim | How it is produced | Evidence and controls |
| --- | --- | --- |
| 1 | `solve_l2_reference` independently solves the cubic network's ℓ₂ hard-margin KKT system; `train(..., "ngd", ...)` runs normalized steepest descent using a log-domain exponential-loss gradient. | `claim_1/` contains the barrier certificate, three-seed directions, checker, source audit, and finite-theorem limitation. |
| 2 | Uses the same independent ℓ₂ reference and `train(..., "momentum", ...)` with normalized heavy-ball momentum and `β=0.9`. | `claim_2/` contains the three-seed alignment records, failed fixed threshold, checker, and controls. |
| 3 | `paper_scale.algebraic_muon_checks()` compares the SVD polar update with the nuclear/spectral dual identity on genuine matrices. | `claim_3/` contains five exact cases, random-feasible controls, and the matrix-sign negative control. |
| 4 | The same algebraic checker combines a matrix polar block with a vector sign block under the joint product max norm. | `claim_4/` contains five exact joint cases and the infeasible elementwise matrix-sign control. |
| 5 | `solve_linf_reference` independently solves the ℓ∞ epigraph KKT system; `train(..., "adam", ...)` runs bias-corrected epsilon-free Adam with the log-domain continuation. | `claim_5/` contains three-seed directions, A1 observations, the independent certificate, checker, and finite-theorem limitation. |
| 6 | `soft_margin_route` scales the certified separator into the paper's loss-below-one region, integrates normalized gradient flow, and evaluates the analytic derivative of the exact soft margin. | `claim_6/` contains the 500-step trajectory, derivative checker, CSV trace, and reversed-flow control. |

The paper's imported judge record used older numbering. The audit maps it to
the current v3 source as follows:

| Imported record | Current v3 source |
| --- | --- |
| Theorem 3.2 | Theorem 3.1 |
| Theorem 3.3 | Theorem 3.2 |
| Corollary 3.4 | Corollary 3.3 |
| Corollary 3.5 | Corollary 3.4 |
| Theorem 3.6 | Theorem 3.5 |
| Theorem 3.1 | Appendix Theorem C.9 |

## What was actually run

The paper's main experiment uses 2,048 MNIST examples, ten random seeds,
logistic loss, homogeneous squared-ReLU/ReLU networks, and a decaying
`t⁻⁰·⁸` learning rate. The audit preserves a three-seed, width-8 MNIST
feasibility route because the paper does not disclose the hidden width,
preprocessing details, or exact subset. That route did not separate and is
reported as blocked evidence.

The strongest theorem-domain route uses the smooth cubic neuron
`f_θ(x) = (xᵀθ)³` with 2,048 dense constraints in 64 dimensions. Its strictly
increasing cube reduces the hard-margin constraints to linear inequalities,
allowing independent ℓ₂ and ℓ∞ barrier KKT references. The two reference
directions have cosine `0.796`, so the norm controls are discriminative. All
accepted runs used local CPU for about 13 minutes; no GPU or Hugging Face
compute was used.

## Branches

The reader-facing branch is [`main`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/main).
Every former `orx/*` experiment line is retained under a descriptive name;
the complete old-to-new mapping, tip hashes, ancestry, and role are in
[`BRANCH_AUDIT.md`](BRANCH_AUDIT.md).

- [`research/validated-5-of-12-baseline`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/research/validated-5-of-12-baseline) — frozen judged baseline and environment.
- [`research/paper-scale-mnist-feasibility`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/research/paper-scale-mnist-feasibility) — paper-facing MNIST capacity and assumption route.
- [`research/cubic-kkt-references`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/research/cubic-kkt-references) — independent nonlinear KKT-reference route.
- [`research/log-domain-optimizer`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/research/log-domain-optimizer) — winning underflow-free continuation.
- [`release/verified-evidence-package`](https://github.com/MachineLearning-Nerd/icml26-adam-muon-implicit-bias/tree/release/verified-evidence-package) — cumulative publication surface and release manifests.

## Reproduce

```bash
uv sync --frozen
uv run --frozen python repro/src/verify_ib.py
```

The full command runs the accepted CPU evidence route and writes claim-level
artifacts beneath `.openresearch/artifacts/`. The notebook displays embedded
results without rerunning the expensive suite:

```bash
uv run marimo edit notebooks/implicit_bias_reproduction.py
uv run marimo run notebooks/implicit_bias_reproduction.py
```

Known limits are recorded in [`STATUS.md`](STATUS.md) and each claim's
`limitations.md`: finite runs do not prove universal asymptotic claims, the
MNIST width/preprocessing are not fully disclosed by the paper, and the audit
does not claim pixel equality or end-to-end CIFAR reproduction.

## Citation

```bibtex
@article{gronich2026implicit,
  title={The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks},
  author={Gronich, Eitan and Vardi, Gal},
  journal={arXiv preprint arXiv:2602.16340},
  year={2026},
  doi={10.48550/arXiv.2602.16340}
}
```

## Thank you

Thank you to **Eitan Gronich and Gal Vardi** for developing and sharing this
careful analysis of optimizer geometry and implicit bias in homogeneous neural
networks. This repository is an independent reproduction and audit intended to
make the paper's claims, assumptions, and evidence easier to inspect; it is
not an official artifact from, or an endorsement by, the authors.

## Maintainer attribution

Repository cleanup, documentation, branch normalization, and approved
publication changes are maintained under the GitHub identity
**MachineLearning-Nerd**.
