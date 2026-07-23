# Adam and Muon implicit bias: a claim-by-claim CPU reproduction

![Correct KKT-direction alignment after log-domain continuation](images/headline-kkt-alignment.svg)

The paper asks which margin geometry is selected when homogeneous neural
networks are trained past zero classification error. Its six imported claims
connect normalized steepest descent to the Euclidean max-margin problem,
momentum to the same geometry, Muon to matrix spectral norm, a Muon–Signum
hybrid to a product max norm, Adam without epsilon to the infinity norm, and
normalized gradient flow to a monotone soft margin.

The original logbook scored 5/12 because all six checks were a 40×5 linear
proxy, one claim copied another claim's boolean, matrix Muon was replaced by a
vector sign update, and the soft-margin threshold was relaxed after failure.
This campaign preserves that evidence but does not reuse any of those pass
conditions.

## Result at a glance

Three claims now have direct, independently checked evidence. Claims 3 and 4
are verified by their exact matrix/vector primal–dual identities. Claim 6 is
verified by both a sampled trajectory and its analytic derivative. Claims 1,
2, and 5 remain **BLOCKED** as universal asymptotic theorems: the finite runs
are informative, but they are not formal proofs.

| Claim | Current v3 source | Result | Strongest observed evidence |
|---|---|---|---|
| 1. Normalized SD → Euclidean KKT | Theorem 3.1 | BLOCKED | Instantiated contract passed; correct-reference cosine 0.9983–0.9987 |
| 2. Momentum SD → Euclidean KKT | Theorem 3.2 | BLOCKED | Correct-reference cosine 0.9890–0.9912, below the fixed 0.995 cutoff |
| 3. Muon = max-spectral steepest descent | Corollary 3.3 | VERIFIED | Five real matrix cases; duality error ≤3.6×10⁻¹⁵ |
| 4. Muon–Signum = product max-norm descent | Corollary 3.4 | VERIFIED | Separate polar/sign blocks attain the joint dual norm |
| 5. Adam ε=0 → infinity-norm KKT | Theorem 3.5 | BLOCKED | Correct-reference cosine 0.9802–0.9865; A1 observed |
| 6. Soft margin is nondecreasing | Appendix Theorem C.9 | VERIFIED | 500/500 nondecreasing steps; minimum analytic log-derivative +3.424 |

These labels are evidence verdicts, not judge points. The live score remains
5/12 until a candidate Space revision is approved, published, and judged.

## What was implemented

The fixed command on every experiment node was:

```text
uv run --frozen python repro/src/verify_ib.py
```

The environment is Python 3.12 with NumPy 2.5.1, locked by `uv.lock`. All
accepted runs used local CPU; Hugging Face `cpu-upgrade` was not needed.

The implementation has two deliberately different model paths:

1. A 2,048-example MNIST even/odd experiment with a one-hidden-layer,
   squared-ReLU, degree-3 homogeneous network. It includes genuine matrix
   Muon and a separate matrix-Muon/vector-Signum hybrid.
2. A smooth cubic neuron, \(f_\theta(x)=(x^\top\theta)^3\), on 2,048 dense
   constraints in 64 dimensions. The cube is strictly increasing, so its
   hard-margin constraints reduce exactly to linear inequalities. This makes
   independent Euclidean and infinity-norm KKT references possible without
   replacing the nonlinear training dynamics.

The reference problems are solved by separate logarithmic-barrier Newton
systems. Their certificates have minimum constraint values above 1,
Euclidean relative stationarity \(7.74\times10^{-5}\), infinity-epigraph
stationarity \(1.02\times10^{-8}\), and duality-gap bounds near
\(2.1\times10^{-6}\). The two reference directions have cosine 0.796, so a
wrong-norm optimizer cannot pass accidentally.

## Why three routes were needed

![Evidence progression across three verification routes](images/route-progression.svg)

The first route was intentionally paper-facing: three seeds, 2,048 MNIST
examples, and a squared-ReLU network. Width 8 never separated the data, so its
negative margins blocked the theorem assumptions. It is retained as a
capacity diagnostic, not described as a reproduction success.

The second route removed the undocumented MNIST width and preprocessing from
the theorem test. The cubic network supplied exact KKT targets, but ordinary
float arithmetic drove losses to numerical zero. Directions then appeared
stable without reaching the predeclared 0.995 KKT-alignment threshold.

The third route represented exponential-loss gradients and optimizer moments
with explicit common log scales. This preserves the exact recurrence while
preventing underflow. Under that representation, normalized SD crossed the
fixed threshold on all seeds. Momentum improved but remained below it; Adam
did not improve under the smaller-step continuation. No threshold was changed.

## Matrix Muon and the hybrid are no longer vector proxies

![Matrix polar identity and elementwise-sign negative control](images/matrix-polar-identity.svg)

For a matrix gradient \(G=U\Sigma V^\top\), the Muon direction
\(-UV^\top\) has spectral norm one and attains
\(-\langle G,D\rangle=\lVert G\rVert_*\). Five rectangular or
rank-deficient cases reproduced this identity at machine precision. An
independent random-feasible search never exceeded the polar objective.

The hybrid check adds a genuine vector block. Its matrix direction is polar,
its vector direction is sign, and their joint primal norm is
\(\max(\lVert D_W\rVert_{\mathrm{sp}},\lVert D_u\rVert_\infty)=1\). The
achieved linear objective equals
\(\lVert G_W\rVert_*+\lVert g_u\rVert_1\), the exact dual norm.

The old implementation's elementwise matrix sign update is now a negative
control. Its spectral norm ranged from 3.29 to 4.73, so the checker rejects it
as infeasible rather than calling it Muon.

## Soft-margin monotonicity uses the paper's quantity

![Soft-margin trajectory after entering the loss-below-one region](images/soft-margin-monotonicity.svg)

The checked quantity is

\[
\widetilde\gamma(\theta)
=
\frac{\log(1/\mathcal L(\theta))}{\lVert\theta\rVert_2^3},
\]

not the hard margin used by the original logbook. The certified separator was
scaled until total exponential loss was 0.00505, satisfying the theorem's
loss-below-one precondition. Across 500 normalized-gradient-flow steps, the
soft margin rose from 179.9 to 244.4. The independently evaluated analytic
log-derivative stayed positive, with minimum +3.424. Reversing the flow made
the derivative negative, so the checker is not vacuous.

## Claim assessments

### Claims 1, 2, and 5

The nonlinear cubic route satisfies smoothness, degree-3 homogeneity,
separability, the required \(t^{-0.8}\) learning-rate asymptotics, and—where
applicable—the observed nonzero-coordinate condition A1. It also gives exact
norm-specific KKT references. Normalized SD directly matches its Euclidean
reference at the instantiated level. Momentum and Adam move toward their
correct references but do not meet the fixed acceptance threshold.

All three remain BLOCKED because a finite collection of trajectories cannot
establish a theorem quantified over every admissible trajectory and every
limit point. A formal proof check or a valid assumption-satisfying
counterexample would be needed to change those universal verdicts.

### Claims 3 and 4

VERIFIED. These corollaries reduce to exact convex dual identities, which are
checked on genuine matrix structures and, for the hybrid, a separate vector
block. Both include an infeasible elementwise-sign negative control.

### Claim 6

VERIFIED. The exact current-v3 soft margin is nondecreasing in the
loss-below-one region, its analytic derivative has the required sign, and the
sign-reversed control fails.

## Source audit and reproducibility

The authoritative source is arXiv v3, retrieved on 2026-07-23 from
`https://arxiv.org/html/2602.16340v3`, SHA-256
`cebe253f9113d1fa18b4e5e91455001f2a1d64260a019385544e232811dc7130`.
The ar5iv candidate was stale and retained only as provenance. The imported
judge numbering maps to current v3 as follows:

| Imported judge record | Current v3 |
|---|---|
| Theorem 3.2 | Theorem 3.1 |
| Theorem 3.3 | Theorem 3.2 |
| Corollary 3.4 | Corollary 3.3 |
| Corollary 3.5 | Corollary 3.4 |
| Theorem 3.6 | Theorem 3.5 |
| Theorem 3.1 | Appendix Theorem C.9 |

The accepted local runs were:

| Experiment branch | Purpose | Run | Runtime |
|---|---|---|---:|
| `orx/validated-5-of-12-judged-baseline` | Freeze and reproduce the judged baseline | `81994ddb-9183-4d33-a17a-14125a7c69b0` | 10 s |
| `orx/paper-scale-mnist-harness-3-seed-feasibility` | Paper-data capacity and assumption audit | `449c2e6f-be0d-4bee-b3e1-696a650cf5e8` | 3 m 02 s |
| `orx/nonlinear-cubic-network-with-independent-kkt-ref` | Independent KKT reference route | `dbf01a5d-9f1a-4895-bd81-bba22b0432a8` | 2 m 56 s |
| `orx/log-domain-asymptotic-optimizer-continuation` | Underflow-free asymptotic continuation | `9584df95-f839-453d-a6fb-64f3fc33c034` | 7 m 16 s |

Accepted runtime was 13 m 24 s of local CPU. Compute cost was $0; no GPU and no
Hugging Face job were used.

Every claim directory under `.openresearch/artifacts/routes/attempt_3_log_domain/`
contains its contract, source audit, method, raw evidence, independent checker,
negative control, pinned environment, verdict, evaluation, and limitations.
The earlier two routes are preserved alongside it.

## Assessment

The strongest honest forecast is an improvement from 5/12 toward 9/12:
Claims 3, 4, and 6 now directly answer every corresponding judge criticism,
while the original toy credit for Claims 1, 2, and 5 remains reachable. This
is a forecast, not a judge result. Publication remains gated on explicit user
approval and a final additive Space-tree check.
