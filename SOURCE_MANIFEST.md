# Paper and source manifest

## Paper identity

- Title: *The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks*
- Authors: Eitan Gronich and Gal Vardi
- Version audited: [arXiv:2602.16340v3](https://arxiv.org/abs/2602.16340v3)
- HTML source: [arXiv HTML v3](https://arxiv.org/html/2602.16340v3)
- OpenReview identifier: `DpIc1cpNKG`
- DOI: `10.48550/arXiv.2602.16340`

## Source pins

The implementation records the official arXiv v3 HTML SHA-256 in
`repro/src/paper_scale.py` and every generated claim contract:

| Source | Pin |
| --- | --- |
| Paper HTML | `cebe253f9113d1fa18b4e5e91455001f2a1d64260a019385544e232811dc7130` |
| Paper identifier | `2602.16340v3` |
| Fixed verifier | `uv run --frozen python repro/src/verify_ib.py` |
| Strongest evidence route | `.openresearch/artifacts/routes/attempt_3_log_domain/` |
| Published evidence revision | `23779315b16f0237884d86130960c2fa6e3f0957` |

## Current source anchors

| Paper object | What it says and how this audit treats it |
| --- | --- |
| Theorem 3.1 | Any normalized steepest-descent direction limit is the direction of a KKT point under the stated assumptions. |
| Theorem 3.2 | Normalized or unnormalized momentum steepest descent has the same norm-dependent KKT conclusion under LR-MSD, T1, and T2. |
| Corollary 3.3 | Simultaneous exact-polar Muon is normalized momentum steepest descent for the max-spectral norm. |
| Corollary 3.4 | Matrix-polar Muon plus vector Signum is normalized momentum steepest descent for the product max norm. |
| Theorem 3.5 | Epsilon-free Adam with `c1 >= c2` targets the ℓ∞ max-margin KKT problem under the paper's assumptions. |
| Appendix Theorem C.9 | The normalized-steepest-descent soft margin is nondecreasing after the loss enters the `<1` region. |
| Section 6 / Appendix D | The paper's empirical setting uses 2,048 MNIST examples, ten seeds, homogeneous networks, logistic loss, and a decaying `t^-0.8` learning rate. |

## Imported-number mapping

The initial judge-facing claim record used a different numbering after the
paper revision. The repository keeps both labels visible:

| Imported record | Current v3 source |
| --- | --- |
| Theorem 3.2 | Theorem 3.1 |
| Theorem 3.3 | Theorem 3.2 |
| Corollary 3.4 | Corollary 3.3 |
| Corollary 3.5 | Corollary 3.4 |
| Theorem 3.6 | Theorem 3.5 |
| Theorem 3.1 | Appendix Theorem C.9 |

## Evidence pins

The winning pre-cleanup scientific branch was
`orx/log-domain-asymptotic-optimizer-continuation` at commit
`bca7b383c83347c030dc5ed769ef88fa013f21da`, with local run
`9584df95-f839-453d-a6fb-64f3fc33c034`. History cleanup changes commit IDs
but preserves the branch contents and evidence files; the full mapping is in
`BRANCH_AUDIT.md`.
