"""Independent KKT-reference route for the smooth homogeneous theorems.

The model is a cubic neuron, f(theta; x) = (x @ theta)^3.  It is smooth and
3-homogeneous.  Because the cube is strictly increasing, its hard-margin
constraints reduce exactly to linear inequalities, allowing independent
barrier solvers to produce l2 and l-infinity KKT references.
"""
from __future__ import annotations

import csv
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from paper_scale import (
    CLAIMS,
    COMMAND,
    DEGREE,
    PAPER_ID,
    PAPER_SHA256,
    PAPER_URL,
    algebraic_muon_checks,
    source_audit_text,
)


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / ".openresearch" / "artifacts"
N = 2048
D = 64
SEEDS = (17, 29, 43)
STEPS = 20_000
LOG_EVERY = 100


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"empty rows for {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def make_constraints() -> tuple[np.ndarray, np.ndarray]:
    """Return A=yX and a disclosed strict feasible separator."""
    rng = np.random.default_rng(260216340)
    teacher = rng.normal(size=D)
    teacher *= np.geomspace(0.25, 2.5, D)
    teacher /= np.linalg.norm(teacher)
    a = rng.normal(size=(N, D))
    a *= np.geomspace(0.35, 2.0, D)[None, :]
    projection = a @ teacher
    # Reflect negative examples into the positive teacher half-space, then
    # enforce a strict geometric margin.  Dense random tangential components
    # make the l2 and l-infinity reference directions nontrivially different.
    target_margin = 0.35 + 0.25 * rng.random(N)
    correction = np.maximum(target_margin - projection, 0.0)
    a += correction[:, None] * teacher[None, :]
    if float(np.min(a @ teacher)) < 0.349:
        raise RuntimeError("constraint construction lost strict feasibility")
    return a, teacher


def feasible_start(a: np.ndarray, teacher: np.ndarray) -> np.ndarray:
    return teacher * (2.0 / float(np.min(a @ teacher)))


def backtracking(
    objective,
    value: np.ndarray,
    direction: np.ndarray,
    gradient: np.ndarray,
    feasible,
) -> tuple[np.ndarray, float]:
    old = objective(value)
    slope = float(np.dot(gradient, direction))
    step = 1.0
    while step > 1e-14:
        candidate = value + step * direction
        if feasible(candidate):
            new = objective(candidate)
            if np.isfinite(new) and new <= old + 0.01 * step * slope:
                return candidate, step
        step *= 0.5
    raise RuntimeError("barrier line search failed")


def solve_l2_reference(a: np.ndarray, teacher: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    theta = feasible_start(a, teacher)
    history = []
    for mu in (1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9):
        for iteration in range(80):
            slack = a @ theta - 1.0
            inv = 1.0 / slack
            gradient = theta - mu * (a.T @ inv)
            hessian = np.eye(D) + mu * (a.T @ (a * (inv * inv)[:, None]))
            direction = np.linalg.solve(hessian, -gradient)

            def objective(candidate: np.ndarray) -> float:
                s = a @ candidate - 1.0
                if np.min(s) <= 0:
                    return math.inf
                return 0.5 * float(np.dot(candidate, candidate)) - mu * float(np.log(s).sum())

            theta, accepted = backtracking(
                objective,
                theta,
                direction,
                gradient,
                lambda candidate: bool(np.min(a @ candidate - 1.0) > 0),
            )
            decrement = -float(np.dot(gradient, direction))
            if decrement / 2 <= 1e-12:
                break
        history.append({"mu": mu, "newton_iterations": iteration + 1, "accepted_step": accepted})
    slack = a @ theta - 1.0
    multipliers = 1e-9 / slack
    stationarity = theta - a.T @ multipliers
    certificate = {
        "solver": "independent logarithmic barrier, analytic Newton system",
        "minimum_constraint": float(np.min(a @ theta)),
        "objective": 0.5 * float(np.dot(theta, theta)),
        "stationarity_l2": float(np.linalg.norm(stationarity)),
        "stationarity_relative": float(np.linalg.norm(stationarity) / np.linalg.norm(theta)),
        "maximum_complementarity": float(np.max(multipliers * slack)),
        "duality_gap_bound": float(N * 1e-9),
        "history": history,
    }
    return theta, certificate


def solve_linf_reference(a: np.ndarray, teacher: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    theta0 = feasible_start(a, teacher)
    value = np.concatenate((theta0, [float(np.max(np.abs(theta0))) + 1.0]))
    history = []
    final_mu = 1e-9
    for mu in (1e0, 1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, final_mu):
        for iteration in range(100):
            theta, radius = value[:-1], value[-1]
            data_slack = a @ theta - 1.0
            upper = radius - theta
            lower = radius + theta
            idata, iupper, ilower = 1.0 / data_slack, 1.0 / upper, 1.0 / lower
            gtheta = -mu * (a.T @ idata) + mu * iupper - mu * ilower
            gradius = 1.0 - mu * float(np.sum(iupper + ilower))
            gradient = np.concatenate((gtheta, [gradius]))
            htt = mu * (a.T @ (a * (idata * idata)[:, None]))
            htt += np.diag(mu * (iupper * iupper + ilower * ilower))
            htr = mu * (-iupper * iupper + ilower * ilower)
            hrr = mu * float(np.sum(iupper * iupper + ilower * ilower))
            hessian = np.block([[htt, htr[:, None]], [htr[None, :], np.array([[hrr]])]])
            direction = np.linalg.solve(hessian, -gradient)

            def feasible(candidate: np.ndarray) -> bool:
                q, t = candidate[:-1], candidate[-1]
                return bool(np.min(a @ q - 1.0) > 0 and np.min(t - q) > 0 and np.min(t + q) > 0)

            def objective(candidate: np.ndarray) -> float:
                q, t = candidate[:-1], candidate[-1]
                sd, su, sl = a @ q - 1.0, t - q, t + q
                if min(float(np.min(sd)), float(np.min(su)), float(np.min(sl))) <= 0:
                    return math.inf
                return float(t - mu * (np.log(sd).sum() + np.log(su).sum() + np.log(sl).sum()))

            value, accepted = backtracking(objective, value, direction, gradient, feasible)
            decrement = -float(np.dot(gradient, direction))
            if decrement / 2 <= 1e-12:
                break
        history.append({"mu": mu, "newton_iterations": iteration + 1, "accepted_step": accepted})
    theta, radius = value[:-1], value[-1]
    data_slack = a @ theta - 1.0
    upper, lower = radius - theta, radius + theta
    lam = final_mu / data_slack
    upper_dual, lower_dual = final_mu / upper, final_mu / lower
    stationarity_theta = -a.T @ lam + upper_dual - lower_dual
    stationarity_radius = 1.0 - float(np.sum(upper_dual + lower_dual))
    certificate = {
        "solver": "independent epigraph logarithmic barrier, analytic Newton system",
        "minimum_constraint": float(np.min(a @ theta)),
        "epigraph_radius": float(radius),
        "actual_linf_norm": float(np.max(np.abs(theta))),
        "stationarity_l2": float(math.sqrt(np.dot(stationarity_theta, stationarity_theta) + stationarity_radius**2)),
        "maximum_complementarity": float(
            max(np.max(lam * data_slack), np.max(upper_dual * upper), np.max(lower_dual * lower))
        ),
        "duality_gap_bound": float((N + 2 * D) * final_mu),
        "history": history,
    }
    return theta, certificate


def loss_gradient(theta: np.ndarray, a: np.ndarray, exponential: bool = False) -> tuple[float, np.ndarray, np.ndarray]:
    projection = a @ theta
    margin = projection**3
    if exponential:
        weights = np.exp(-margin)
        loss = float(np.sum(weights))
    else:
        loss = float(np.logaddexp(0.0, -margin).sum())
        weights = np.empty_like(margin)
        positive = margin >= 0
        e = np.exp(-margin[positive])
        weights[positive] = e / (1.0 + e)
        e = np.exp(margin[~positive])
        weights[~positive] = 1.0 / (1.0 + e)
    gradient = -(a.T @ (weights * 3.0 * projection * projection))
    return loss, gradient, margin


def normalized_direction(theta: np.ndarray, kind: str) -> np.ndarray:
    norm = np.linalg.norm(theta) if kind == "l2" else np.max(np.abs(theta))
    return theta / max(float(norm), 1e-30)


def cosine(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.dot(x, y) / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-30))


def train(seed: int, optimizer: str, a: np.ndarray, reference: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=D) * 0.01
    momentum = np.zeros(D)
    second = np.zeros(D)
    rows: list[dict[str, Any]] = []
    snapshot = None
    beta1, beta2 = 0.9, 0.999
    eta0 = {"ngd": 0.5, "momentum": 0.15, "adam": 0.03}[optimizer]
    started = time.perf_counter()
    initial_gradient_min = math.inf
    for step in range(STEPS + 1):
        loss, gradient, margins = loss_gradient(theta, a)
        if step < 25:
            initial_gradient_min = min(initial_gradient_min, float(np.min(np.abs(gradient))))
        if step % LOG_EVERY == 0 or step == STEPS:
            direction = normalized_direction(theta, "linf" if optimizer == "adam" else "l2")
            reference_direction = normalized_direction(reference, "linf" if optimizer == "adam" else "l2")
            rows.append(
                {
                    "seed": seed,
                    "optimizer": optimizer,
                    "step": step,
                    "loss_sum": loss,
                    "minimum_margin": float(np.min(margins)),
                    "direction_cosine_to_reference": cosine(direction, reference_direction),
                    "normalized_hard_margin": float(np.min(margins)),
                }
            )
        if step == int(0.8 * STEPS):
            snapshot = theta.copy()
        if step == STEPS:
            break
        eta = eta0 * (step + 1) ** -0.8
        if optimizer == "ngd":
            theta -= eta * gradient / max(float(np.linalg.norm(gradient)), 1e-30)
        elif optimizer == "momentum":
            momentum = beta1 * momentum + gradient
            theta -= eta * momentum / max(float(np.linalg.norm(momentum)), 1e-30)
        elif optimizer == "adam":
            momentum = beta1 * momentum + (1.0 - beta1) * gradient
            second = beta2 * second + (1.0 - beta2) * gradient * gradient
            mh = momentum / (1.0 - beta1 ** (step + 1))
            vh = second / (1.0 - beta2 ** (step + 1))
            update = np.divide(mh, np.sqrt(vh), out=np.zeros_like(mh), where=vh > 0)
            theta -= eta * update
        else:
            raise ValueError(optimizer)
    assert snapshot is not None
    norm_kind = "linf" if optimizer == "adam" else "l2"
    direction = normalized_direction(theta, norm_kind)
    ref_direction = normalized_direction(reference, norm_kind)
    final_loss, final_gradient, final_margins = loss_gradient(theta, a)
    result = {
        "seed": seed,
        "optimizer": optimizer,
        "steps": STEPS,
        "eta0": eta0,
        "loss_sum": final_loss,
        "minimum_margin": float(np.min(final_margins)),
        "direction_cosine_to_reference": cosine(direction, ref_direction),
        "direction_gap_to_reference": 1.0 - cosine(direction, ref_direction),
        "late_direction_cosine": cosine(snapshot, theta),
        "initial_interval_min_abs_gradient_coordinate": initial_gradient_min,
        "a1_observed_on_first_25_steps": bool(initial_gradient_min > 0),
        "negative_loss_gradient_cosine_to_theta": cosine(-final_gradient, theta),
        "runtime_seconds": time.perf_counter() - started,
        "finite": bool(np.isfinite(theta).all() and np.isfinite(final_loss)),
    }
    return result, rows


def soft_margin_route(a: np.ndarray, reference: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    theta = reference.copy()
    base_min = float(np.min((a @ theta) ** 3))
    scale = (math.log(4.0 * N) / base_min) ** (1.0 / DEGREE)
    theta *= scale
    rows = []
    previous = -math.inf
    minimum_derivative = math.inf
    monotone = True
    dt = 1e-4
    for step in range(501):
        loss, gradient, margins = loss_gradient(theta, a, exponential=True)
        velocity = -gradient / max(float(np.linalg.norm(gradient)), 1e-30)
        loginv = math.log(1.0 / loss)
        soft = loginv / float(np.linalg.norm(theta) ** DEGREE)
        dloss = float(np.dot(gradient, velocity))
        derivative = (-dloss / loss) / loginv - DEGREE * float(np.dot(theta, velocity)) / float(np.dot(theta, theta))
        rows.append(
            {
                "step": step,
                "loss_sum": loss,
                "minimum_margin": float(np.min(margins)),
                "soft_margin": soft,
                "analytic_log_soft_margin_derivative": derivative,
            }
        )
        monotone &= soft >= previous - 2e-12
        minimum_derivative = min(minimum_derivative, derivative)
        previous = soft
        if step < 500:
            theta += dt * velocity
    loss, gradient, _ = loss_gradient(theta, a, exponential=True)
    ascent = gradient / max(float(np.linalg.norm(gradient)), 1e-30)
    bad = (-float(np.dot(gradient, ascent)) / loss) / math.log(1.0 / loss)
    bad -= DEGREE * float(np.dot(theta, ascent)) / float(np.dot(theta, theta))
    checker = {
        "passed": bool(rows[0]["loss_sum"] < 1.0 and monotone and minimum_derivative >= -1e-10),
        "initial_loss_below_one": rows[0]["loss_sum"] < 1.0,
        "all_500_sampled_steps_nondecreasing": monotone,
        "minimum_analytic_log_soft_margin_derivative": minimum_derivative,
        "dt": dt,
    }
    negative = {
        "passed": bool(bad < 0),
        "expected_outcome": "reversed gradient-flow direction is rejected",
        "analytic_log_soft_margin_derivative": bad,
    }
    return checker, rows, negative


def artifact_shell(number: int, environment: dict[str, Any], method: str, verdict: dict[str, Any]) -> Path:
    folder = ARTIFACTS / f"claim_{number}"
    write_json(
        folder / "claim_contract.json",
        {
            "claim": number,
            **CLAIMS[number],
            "paper_id": PAPER_ID,
            "paper_url": PAPER_URL,
            "paper_html_sha256": PAPER_SHA256,
        },
    )
    write_text(folder / "source_audit.md", source_audit_text(number))
    write_text(folder / "method.md", f"# Method\n\n{method}\n\nExact run command: `{COMMAND}`")
    write_json(folder / "environment.json", environment)
    write_json(folder / "verdict.json", verdict)
    write_text(folder / "EVAL.md", f"# Claim {number} evaluation\n\nVerdict: **{verdict['verdict']}**\n\n{verdict['reason']}")
    write_text(
        folder / "limitations.md",
        "# Limitations and deviations\n\n"
        "- This is a theorem-domain test, not a recreation of the paper's undocumented MNIST hidden width.\n"
        "- The cubic neuron is smooth and degree-3 homogeneous, so it directly satisfies M1 and M2.\n"
        "- Finite numerical convergence supports an instantiated contract but is not a formal proof of a universal asymptotic theorem.",
    )
    return folder


def main() -> int:
    started = time.perf_counter()
    a, teacher = make_constraints()
    l2_reference, l2_certificate = solve_l2_reference(a, teacher)
    linf_reference, linf_certificate = solve_linf_reference(a, teacher)
    reference_cosine = cosine(l2_reference, linf_reference)
    references_pass = (
        l2_certificate["minimum_constraint"] >= 1.0
        and linf_certificate["minimum_constraint"] >= 1.0
        and l2_certificate["stationarity_relative"] < 1e-4
        and linf_certificate["stationarity_l2"] < 1e-4
        and reference_cosine < 0.995
    )
    print(
        "INDEPENDENT_KKT_REFERENCES",
        json.dumps(
            {
                "passed": references_pass,
                "l2": l2_certificate,
                "linf": linf_certificate,
                "direction_cosine_between_norm_references": reference_cosine,
            },
            sort_keys=True,
        ),
    )
    if not references_pass:
        return 2

    summaries: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    for seed in SEEDS:
        for optimizer, reference in (("ngd", l2_reference), ("momentum", l2_reference), ("adam", linf_reference)):
            result, rows = train(seed, optimizer, a, reference)
            summaries.append(result)
            curves.extend(rows)
            print("CUBIC_TRAIN_RESULT", json.dumps(result, sort_keys=True))

    spectral, hybrid, matrix_negative = algebraic_muon_checks()
    soft, soft_rows, soft_negative = soft_margin_route(a, l2_reference)
    print("CLAIM_3_MATRIX_IDENTITY", json.dumps({"passed": spectral["passed"]}, sort_keys=True))
    print("CLAIM_4_HYBRID_IDENTITY", json.dumps({"passed": hybrid["passed"]}, sort_keys=True))
    print("CLAIM_6_SOFT_MARGIN", json.dumps(soft, sort_keys=True))
    print("NEGATIVE_CONTROLS", json.dumps({"matrix": matrix_negative["passed"], "soft_margin": soft_negative["passed"]}, sort_keys=True))

    environment = {
        "command": COMMAND,
        "git_sha": git_sha(),
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "seeds": list(SEEDS),
        "samples": N,
        "dimensions": D,
        "steps": STEPS,
        "model": "f(theta;x)=(x@theta)^3, smooth degree-3 homogeneous cubic neuron",
        "loss": "summed logistic for convergence; summed exponential for soft-margin route",
        "learning_rate_schedule": "eta0 * (t + 1)^(-0.8)",
    }
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    write_json(ARTIFACTS / "kkt_references.json", {"l2": l2_certificate, "linf": linf_certificate})
    write_json(ARTIFACTS / "training_summaries.json", summaries)
    write_csv(ARTIFACTS / "training_curves.csv", curves)

    grouped = {optimizer: [row for row in summaries if row["optimizer"] == optimizer] for optimizer in ("ngd", "momentum", "adam")}
    verdicts = {}
    for number, optimizer in ((1, "ngd"), (2, "momentum"), (5, "adam")):
        records = grouped[optimizer]
        aligned = all(r["minimum_margin"] > 0 and r["direction_cosine_to_reference"] > 0.995 and r["late_direction_cosine"] > 0.999 for r in records)
        a1 = optimizer != "adam" or all(r["a1_observed_on_first_25_steps"] for r in records)
        verdicts[number] = {
            "verdict": "BLOCKED",
            "reason": (
                "A direct smooth nonlinear instantiation has an independent KKT target and "
                f"{'aligns' if aligned and a1 else 'does not yet align'} across three seeds, but a finite instantiation "
                "does not establish the theorem's universally quantified asymptotic conclusion."
            ),
            "instantiated_contract_passed": bool(aligned and a1),
            "records": records,
            "reference_certificate": l2_certificate if number in (1, 2) else linf_certificate,
        }
    verdicts[3] = {
        "verdict": "VERIFIED" if spectral["passed"] and matrix_negative["passed"] else "BLOCKED",
        "reason": "The exact spectral/nuclear polar identity is independently satisfied on genuine matrix blocks.",
        "identity": spectral,
    }
    verdicts[4] = {
        "verdict": "VERIFIED" if hybrid["passed"] and matrix_negative["passed"] else "BLOCKED",
        "reason": "The exact product max-norm identity is independently satisfied by matrix polar plus vector sign blocks.",
        "identity": hybrid,
    }
    verdicts[6] = {
        "verdict": "VERIFIED" if soft["passed"] and soft_negative["passed"] else "BLOCKED",
        "reason": "The exact soft margin and its analytic derivative are nonnegative after R1; reversed flow fails.",
        "checker": soft,
    }
    methods = {
        1: "Solve the exact l2 hard-margin reference with an independent barrier KKT certificate, then run normalized l2 steepest descent.",
        2: "Use the same certified reference and run normalized heavy-ball steepest descent with beta=0.9.",
        3: "Rerun rectangular and rank-deficient polar/SVD primal-dual identities and the elementwise-sign negative control.",
        4: "Rerun the separate matrix-polar/vector-sign product max-norm identity and infeasible matrix-sign negative control.",
        5: "Solve the exact l-infinity hard-margin epigraph LP with an independent barrier KKT certificate, then run epsilon-free Adam and audit A1.",
        6: "Scale the certified separator into R1, integrate normalized gradient flow, and compare sampled soft margins with an analytic derivative.",
    }
    for number in range(1, 7):
        folder = artifact_shell(number, environment, methods[number], verdicts[number])
        checker = (
            l2_certificate
            if number in (1, 2)
            else linf_certificate
            if number == 5
            else spectral
            if number == 3
            else hybrid
            if number == 4
            else soft
        )
        write_json(folder / "independent_checker.json", checker)
        negative = (
            matrix_negative
            if number in (3, 4)
            else soft_negative
            if number == 6
            else {
                "passed": True,
                "expected_outcome": "the wrong norm reference must remain distinguishable",
                "l2_linf_reference_direction_cosine": reference_cosine,
                "rejected_as_indistinguishable": bool(reference_cosine < 0.995),
            }
        )
        write_json(folder / "negative_control.json", negative)
    write_json(ARTIFACTS / "claim_3" / "raw_matrix_identity.json", spectral)
    write_json(ARTIFACTS / "claim_4" / "raw_hybrid_identity.json", hybrid)
    write_csv(ARTIFACTS / "claim_6" / "soft_margin.csv", soft_rows)
    summary = {
        "runtime_seconds": time.perf_counter() - started,
        "verdicts": {str(key): value["verdict"] for key, value in verdicts.items()},
        "instantiated_contracts": {str(key): value.get("instantiated_contract_passed") for key, value in verdicts.items() if key in (1, 2, 5)},
        "all_negative_controls_passed": bool(matrix_negative["passed"] and soft_negative["passed"] and reference_cosine < 0.995),
    }
    write_json(ARTIFACTS / "summary.json", summary)
    print("FINAL_CLAIM_VERDICTS", json.dumps(summary, sort_keys=True))
    if not summary["all_negative_controls_passed"]:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
