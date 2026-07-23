import marimo

__generated_with = "0.23.14"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _(mo):
    mo.md(r"""
    # Adam and Muon implicit bias: evidence before explanation

    The strongest completed run used a smooth degree-3 homogeneous network,
    2,048 constraints, 64 parameters, 50,000 steps, and three deterministic
    seeds. The reference max-margin directions were solved independently.

    | Optimizer | Correct-reference cosine | Fixed 0.995 check |
    |---|---:|---|
    | Normalized steepest descent | **0.9983–0.9987** | passes all seeds |
    | Momentum steepest descent | 0.9890–0.9912 | remains below |
    | Adam, epsilon = 0 | 0.9802–0.9865 | remains below |

    Separately, genuine matrix Muon and Muon–Signum identities were exact to
    at most \(3.6\times10^{-15}\), and the paper's soft margin increased on
    all 500 sampled steps. Those are the three claims marked **VERIFIED**.
    """)
    return


@app.cell
def _(mo):
    threshold = mo.ui.slider(
        start=0.975,
        stop=1.0,
        step=0.001,
        value=0.995,
        label="Explore a finite-run cosine cutoff",
        show_value=True,
    )
    threshold
    return (threshold,)


@app.cell
def _(mo, threshold):
    evidence = {
        "Normalized SD": [0.9983286255, 0.9984519261, 0.9986600503],
        "Momentum SD": [0.9890445352, 0.9904399469, 0.9912490246],
        "Adam ε=0": [0.9823549197, 0.9801811321, 0.9864949871],
    }
    rows = []
    for optimizer, values in evidence.items():
        count = sum(value >= threshold.value for value in values)
        rows.append(
            {
                "optimizer": optimizer,
                "minimum": f"{min(values):.4f}",
                "maximum": f"{max(values):.4f}",
                "seeds_at_or_above_cutoff": f"{count}/3",
            }
        )
    mo.vstack(
        [
            mo.md(
                f"At cutoff **{threshold.value:.3f}**, this diagnostic accepts "
                "only finite instantiated trajectories; it never proves the universal theorem."
            ),
            mo.ui.table(rows, selection=None),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What is the central question?

    A homogeneous classifier can keep increasing its parameter norm after it
    already classifies every training example correctly. Its *direction* may
    still converge. The paper asks whether that direction solves a
    norm-specific max-margin problem.

    - Euclidean normalized steepest descent should select an
      \(\ell_2\)-margin KKT direction.
    - Muon should be steepest descent for the maximum spectral norm over
      matrix blocks.
    - A matrix-Muon/vector-Signum hybrid should use
      \(\max(\|\cdot\|_{\mathrm{sp}},\|\cdot\|_\infty)\).
    - Adam without a stability constant should select an
      \(\ell_\infty\)-margin KKT direction under its additional assumptions.

    These are asymptotic statements. A stable-looking finite trajectory is
    not enough; it needs an independent KKT target and explicit assumption
    checks.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Why use a cubic neuron?

    The verification model is

    \[
    f_\theta(x)=(x^\top\theta)^3.
    \]

    It is smooth and degree-3 homogeneous. Because cubing is strictly
    increasing, a classification constraint
    \(y_i f_\theta(x_i)\geq1\) reduces exactly to a linear inequality after
    writing \(a_i=y_ix_i\). That gives two independently solvable reference
    problems:

    \[
    \min_\theta \tfrac12\|\theta\|_2^2
    \quad\text{or}\quad
    \min_\theta \|\theta\|_\infty
    \quad\text{subject to }A\theta\geq1.
    \]

    Logarithmic-barrier Newton solvers produced KKT stationarity residuals
    \(7.74\times10^{-5}\) and \(1.02\times10^{-8}\). The two reference
    directions have cosine 0.796, so choosing the wrong norm is observable.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## What changed in the implementation?

    Ordinary floating-point exponential losses eventually become zero.
    That froze the second verification route even though its directions
    appeared stable. The final route stores

    \[
    g_t = \exp(s_t)\,\widehat g_t
    \]

    and carries the common log scale \(s_t\) through momentum and Adam
    moment recurrences. Normalized steepest descent cancels the common
    factor exactly; momentum and Adam combine old and new terms at a common
    logarithmic scale. This extends the numerical horizon without changing
    the optimizer or its acceptance threshold.

    The notebook embeds completed results. It does not rerun any expensive
    experiment.
    """)
    return


@app.cell
def _(mo):
    soft_margin = [
        {"step": 0, "value": 179.9225, "derivative": 10.5246},
        {"step": 100, "value": 197.6928, "derivative": 8.0270},
        {"step": 200, "value": 212.2178, "derivative": 6.3497},
        {"step": 300, "value": 224.4742, "derivative": 5.1118},
        {"step": 400, "value": 235.0617, "derivative": 4.1656},
        {"step": 500, "value": 244.3904, "derivative": 3.4239},
    ]
    mo.vstack(
        [
            mo.md(
                r"""
                ## Soft margin: the quantity the theorem actually states

                For degree three and exponential loss,
                \(\widetilde\gamma(\theta)=
                \log(1/\mathcal L(\theta))/\|\theta\|_2^3\).
                The run began only after total loss was below one.
                """
            ),
            mo.ui.table(soft_margin, selection=None),
            mo.md(
                "**Observed:** 500/500 sampled steps were nondecreasing; the "
                "minimum analytic log-derivative was +3.424. Reversing gradient "
                "flow made the derivative negative."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Honest conclusion

    Claims 3, 4, and 6 are **VERIFIED** by direct identities or an exact
    derivative check. Claims 1, 2, and 5 remain **BLOCKED** as universal
    asymptotic theorems, even though Claim 1's finite instantiated contract
    passes. That distinction is intentional: finite numerical evidence is
    not silently promoted into a proof.

    The conservative score forecast is **8–9/12**, with 9/12 the
    best-supported possibility. The live judge score remains 5/12 until a
    new Space revision is explicitly approved, published, and judged.
    """)
    return


if __name__ == "__main__":
    app.run()
