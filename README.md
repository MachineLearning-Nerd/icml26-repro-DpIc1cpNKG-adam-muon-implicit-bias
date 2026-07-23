# Reproduction: implicit bias of Adam and Muon

[![Open in molab](https://marimo.io/molab-shield.svg)](https://molab.marimo.io/github/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/blob/master/notebooks/implicit_bias_reproduction.py)

This repository reproduces six theoretical claims from [*The Implicit Bias of
Adam and Muon on Smooth Homogeneous Neural Networks*](https://arxiv.org/abs/2602.16340)
claim by claim. The evidence package is published at Hugging Face revision
[`23779315b16f0237884d86130960c2fa6e3f0957`](https://huggingface.co/spaces/DineshAI/DpIc1cpNKG/commit/23779315b16f0237884d86130960c2fa6e3f0957)
and is awaiting judge. The live score remains **5/12**; no increase is claimed.

The strongest completed run used a smooth degree-3 homogeneous cubic network,
2,048 constraints, 64 parameters, three seeds, independently certified
\(\ell_2\) and \(\ell_\infty\) KKT references, and an underflow-free
log-domain optimizer recurrence on local CPU.

- **Assessment:** Claims 3 (matrix Muon), 4 (Muon–Signum), and 6 (soft-margin
  monotonicity) are VERIFIED. Claims 1, 2, and 5 remain BLOCKED as universal
  asymptotic theorems rather than being promoted from finite experiments.
- **Paper number:** the paper reports directional cosine above 0.99 throughout
  the second half of its ten-seed MNIST runs.
- **Observed number:** correct-reference cosine was 0.9983–0.9987 for
  normalized SD, 0.9890–0.9912 for momentum SD, and 0.9802–0.9865 for Adam
  without epsilon. Claim 6 had 500/500 nondecreasing sampled steps and minimum
  analytic log-soft-margin derivative +3.424.
- **Substitutions:** the direct MNIST feasibility route used width 8 and three
  seeds because the paper omits hidden width, preprocessing, and exact subset;
  it did not separate and is reported only as a blocked diagnostic. The
  strongest theorem-domain route uses a cubic homogeneous neuron whose KKT
  references can be solved independently.
- **Compute:** local CPU only, 13 m 24 s across accepted runs, $0. No GPU and
  no Hugging Face compute were used.

Read the [illustrated claim-by-claim report](reports/implicit-bias-reproduction/report.md)
or open the [self-contained tutorial notebook](notebooks/implicit_bias_reproduction.py).
The notebook embeds the completed evidence and does not rerun expensive work.

## Experiment log

Every formal node inherited the exact same command:
`uv run --frozen python repro/src/verify_ib.py`.

| Branch / experiment | Purpose or change | Exact run command | Assessment / outcome | Compute |
|---|---|---|---|---|
| [`orx/validated-5-of-12-judged-baseline`](https://github.com/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/tree/orx/validated-5-of-12-judged-baseline) | Freeze uv environment and reproduce the judged 40×5 proxy | `uv run --frozen python repro/src/verify_ib.py` | Exact judged numbers reproduced; live assessment remains 5/12 | local CPU, 10 s |
| [`orx/paper-scale-mnist-harness-3-seed-feasibility`](https://github.com/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/tree/orx/paper-scale-mnist-harness-3-seed-feasibility) | Replace vectors with MNIST squared-ReLU matrices and a separate hybrid | `uv run --frozen python repro/src/verify_ib.py` | Claims 3–4 identities verified; width 8 did not separate, so other claims blocked | local CPU, 3 m 02 s |
| [`orx/nonlinear-cubic-network-with-independent-kkt-ref`](https://github.com/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/tree/orx/nonlinear-cubic-network-with-independent-kkt-ref) | Add independently certified norm-specific KKT references | `uv run --frozen python repro/src/verify_ib.py` | Claim 6 verified; ordinary arithmetic froze before the 0.995 KKT cutoff | local CPU, 2 m 56 s |
| [`orx/log-domain-asymptotic-optimizer-continuation`](https://github.com/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/tree/orx/log-domain-asymptotic-optimizer-continuation) | Preserve exact moment ratios after exponential-loss underflow | `uv run --frozen python repro/src/verify_ib.py` | Winning scientific run: Claims 3, 4, 6 verified; Claim 1 instantiated check passes | local CPU, 7 m 16 s |
| [`orx/cumulative-release-evidence-package`](https://github.com/MachineLearning-Nerd/icml26-repro-DpIc1cpNKG-adam-muon-implicit-bias/tree/orx/cumulative-release-evidence-package) | Additive evidence, report, notebook, and release manifests | Not run as an experiment (publication surface) | Published to the existing Space; awaiting judge | none |
| `master` | Public landing page | Not run as an experiment (publication surface) | Mirrors the approved text evidence and report | none |

## Reproduce

```bash
uv sync --frozen
uv run --frozen python repro/src/verify_ib.py
```

The run exits nonzero if an independent checker or negative control fails.
Claim-level evidence is written beneath `.openresearch/artifacts/`.

## Source and numbering

The audited source is arXiv v3, retrieved 2026-07-23, official HTML SHA-256
`cebe253f9113d1fa18b4e5e91455001f2a1d64260a019385544e232811dc7130`.
The imported judge record uses older numbering; the report records the exact
mapping to current Theorems 3.1, 3.2, 3.5, Corollaries 3.3–3.4, and Appendix
Theorem C.9.
