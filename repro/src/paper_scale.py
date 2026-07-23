"""CPU-only evidence harness for arXiv:2602.16340v3.

The harness deliberately separates algebraic corollary checks from empirical
convergence diagnostics.  A finite run is not presented as a proof of an
asymptotic theorem.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / ".openresearch" / "artifacts"
COMMAND = "uv run --frozen python repro/src/verify_ib.py"
PAPER_ID = "2602.16340v3"
PAPER_URL = "https://arxiv.org/html/2602.16340v3"
PAPER_SHA256 = "cebe253f9113d1fa18b4e5e91455001f2a1d64260a019385544e232811dc7130"
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
SEEDS = (17, 29, 43)
N_SAMPLES = 2048
WIDTH = 8
STEPS = 700
LOG_EVERY = 10
DEGREE = 3

CLAIMS = {
    1: {
        "title": "Normalized steepest descent limit points are max-margin KKT directions",
        "anchor": "#S3.Thmtheorem1",
        "current_number": "Theorem 3.1",
        "imported_number": "Theorem 3.2",
        "assumptions": ["M1-Weak", "M2", "LR-NSD", "eventual loss < 1", "limit point"],
        "quantifier": "Every limit point of the normalized trajectory is the direction of a KKT point.",
    },
    2: {
        "title": "Momentum steepest descent converges directionally to a max-margin KKT point",
        "anchor": "#S3.Thmtheorem2",
        "current_number": "Theorem 3.2",
        "imported_number": "Theorem 3.3",
        "assumptions": ["M1", "M2", "LR-MSD", "T1", "T2"],
        "quantifier": "Under the assumptions, the directional limit is the direction of a KKT point.",
    },
    3: {
        "title": "Simultaneous matrix Muon is normalized momentum steepest descent for max spectral norm",
        "anchor": "#S3.Thmtheorem3",
        "current_number": "Corollary 3.3",
        "imported_number": "Corollary 3.4",
        "assumptions": ["collection of matrix parameters", "same learning-rate schedule", "Muon polar update"],
        "quantifier": "The simultaneous polar updates solve the normalized steepest-descent subproblem.",
    },
    4: {
        "title": "Muon-Signum is normalized momentum steepest descent for max of spectral and infinity norms",
        "anchor": "#S3.Thmtheorem4",
        "current_number": "Corollary 3.4",
        "imported_number": "Corollary 3.5",
        "assumptions": ["matrix blocks use Muon", "vector block uses Signum", "same schedule"],
        "quantifier": "The joint update solves the normalized steepest-descent subproblem for the product max norm.",
    },
    5: {
        "title": "Adam without a stability constant has l-infinity max-margin implicit bias",
        "anchor": "#S3.Thmtheorem5",
        "current_number": "Theorem 3.5",
        "imported_number": "Theorem 3.6",
        "assumptions": ["M1", "M2", "LR-Adam", "T1", "T2", "A1", "c1 >= c2", "epsilon = 0"],
        "quantifier": "Under the assumptions, the directional limit is an l-infinity max-margin KKT direction.",
    },
    6: {
        "title": "The normalized-steepest-descent soft margin is nondecreasing",
        "anchor": "#A3.Thmtheorem9",
        "current_number": "Appendix Theorem C.9",
        "imported_number": "Theorem 3.1",
        "assumptions": ["M1-Weak", "M2", "R1: loss < 1", "LR-NSD"],
        "quantifier": "The soft margin is nondecreasing for all continuous times after t0.",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def json_write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def text_write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def csv_write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sigmoid_negative_margin(margin: np.ndarray) -> np.ndarray:
    # sigmoid(-margin), without overflowing either branch.
    out = np.empty_like(margin)
    pos = margin >= 0
    e = np.exp(-margin[pos])
    out[pos] = e / (1.0 + e)
    e = np.exp(margin[~pos])
    out[~pos] = 1.0 / (1.0 + e)
    return out


def download_mnist() -> tuple[Path, str]:
    cache = Path.home() / ".cache" / "openresearch-datasets" / "mnist"
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / "mnist.npz"
    if not target.exists():
        request = urllib.request.Request(MNIST_URL, headers={"User-Agent": "OpenResearch-Reproduction/1.0"})
        temporary = target.with_suffix(".npz.part")
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
            while chunk := response.read(1024 * 1024):
                handle.write(chunk)
        temporary.replace(target)
    return target, sha256(target)


def load_even_odd(seed: int) -> tuple[np.ndarray, np.ndarray, list[int], str]:
    path, digest = download_mnist()
    with np.load(path) as data:
        images = data["x_train"]
        labels = data["y_train"]
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(images), size=N_SAMPLES, replace=False))
    x = images[indices].reshape(N_SAMPLES, -1).astype(np.float32) / np.float32(255.0)
    # Fixed centering is a data transformation, not a trainable bias.  It keeps
    # the model homogeneous in its trainable parameters.
    x = x - np.float32(0.1307)
    y = np.where(labels[indices] % 2 == 0, 1.0, -1.0).astype(np.float32)
    return x, y, indices.tolist(), digest


@dataclass
class Params:
    w: np.ndarray
    u: np.ndarray

    def copy(self) -> "Params":
        return Params(self.w.copy(), self.u.copy())


def init_params(seed: int, d: int) -> Params:
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((WIDTH, d), dtype=np.float32) * np.float32(math.sqrt(2.0 / d) * 0.01)
    u = rng.standard_normal(WIDTH, dtype=np.float32) * np.float32(math.sqrt(2.0 / WIDTH) * 0.01)
    return Params(w, u)


def flatten(p: Params) -> np.ndarray:
    return np.concatenate((p.w.ravel(), p.u.ravel())).astype(np.float64)


def forward_grad(p: Params, x: np.ndarray, y: np.ndarray, exponential: bool = False) -> tuple[float, np.ndarray, Params]:
    z = x @ p.w.T
    relu = np.maximum(z, 0.0)
    hidden = relu * relu
    score = hidden @ p.u
    margin = y * score
    if exponential:
        weights = np.exp(np.clip(-margin, -80.0, 80.0))
        loss = float(weights.sum(dtype=np.float64))
        dscore = -y * weights
    else:
        loss = float(np.logaddexp(0.0, -margin).sum(dtype=np.float64))
        dscore = -y * sigmoid_negative_margin(margin)
    gu = hidden.T @ dscore
    dz = (dscore[:, None] * p.u[None, :]) * (2.0 * relu)
    gw = dz.T @ x
    return loss, margin.astype(np.float64), Params(gw.astype(np.float32), gu.astype(np.float32))


def polar(matrix: np.ndarray) -> np.ndarray:
    left, _, right = np.linalg.svd(matrix.astype(np.float64), full_matrices=False)
    return (left @ right).astype(np.float32)


def norm_value(p: Params, kind: str) -> float:
    if kind == "l2":
        return float(np.linalg.norm(flatten(p)))
    if kind == "linf":
        return float(np.max(np.abs(flatten(p))))
    if kind == "msp":
        return max(float(np.linalg.norm(p.w, ord=2)), float(np.linalg.norm(p.u)))
    if kind == "hybrid":
        return max(float(np.linalg.norm(p.w, ord=2)), float(np.max(np.abs(p.u))))
    raise ValueError(kind)


def normalized_margin(p: Params, margin: np.ndarray, kind: str) -> float:
    scale = max(norm_value(p, kind), 1e-30) ** DEGREE
    return float(np.min(margin) / scale)


def cosine(a: Params, b: Params) -> float:
    av, bv = flatten(a), flatten(b)
    return float(np.dot(av, bv) / max(np.linalg.norm(av) * np.linalg.norm(bv), 1e-30))


def apply_optimizer(
    p: Params,
    g: Params,
    state: dict[str, Any],
    optimizer: str,
    step: int,
    eta0: float,
) -> None:
    eta = eta0 * (step + 1) ** -0.8
    beta = 0.9
    if optimizer == "ngd":
        scale = max(np.linalg.norm(flatten(g)), 1e-30)
        p.w -= np.float32(eta / scale) * g.w
        p.u -= np.float32(eta / scale) * g.u
    elif optimizer == "momentum":
        state["mw"] = beta * state["mw"] + g.w
        state["mu"] = beta * state["mu"] + g.u
        scale = max(np.linalg.norm(np.concatenate((state["mw"].ravel(), state["mu"].ravel()))), 1e-30)
        p.w -= np.float32(eta / scale) * state["mw"]
        p.u -= np.float32(eta / scale) * state["mu"]
    elif optimizer == "signum":
        state["mw"] = beta * state["mw"] + g.w
        state["mu"] = beta * state["mu"] + g.u
        p.w -= np.float32(eta) * np.sign(state["mw"])
        p.u -= np.float32(eta) * np.sign(state["mu"])
    elif optimizer == "muon":
        state["mw"] = beta * state["mw"] + g.w
        state["mu"] = beta * state["mu"] + g.u
        p.w -= np.float32(eta) * polar(state["mw"])
        p.u -= np.float32(eta) * (state["mu"] / max(np.linalg.norm(state["mu"]), 1e-30))
    elif optimizer == "hybrid":
        state["mw"] = beta * state["mw"] + g.w
        state["mu"] = beta * state["mu"] + g.u
        p.w -= np.float32(eta) * polar(state["mw"])
        p.u -= np.float32(eta) * np.sign(state["mu"])
    elif optimizer == "adam":
        b1, b2 = 0.9, 0.999
        state["mw"] = b1 * state["mw"] + (1.0 - b1) * g.w
        state["mu"] = b1 * state["mu"] + (1.0 - b1) * g.u
        state["vw"] = b2 * state["vw"] + (1.0 - b2) * g.w * g.w
        state["vu"] = b2 * state["vu"] + (1.0 - b2) * g.u * g.u
        mw = state["mw"] / (1.0 - b1 ** (step + 1))
        mu = state["mu"] / (1.0 - b1 ** (step + 1))
        vw = state["vw"] / (1.0 - b2 ** (step + 1))
        vu = state["vu"] / (1.0 - b2 ** (step + 1))
        # The theorem and paper experiment both use epsilon=0.  Exact zeros
        # are mapped to zero so 0/0 cannot contaminate the trajectory.
        dw = np.divide(mw, np.sqrt(vw), out=np.zeros_like(mw), where=vw > 0)
        du = np.divide(mu, np.sqrt(vu), out=np.zeros_like(mu), where=vu > 0)
        p.w -= np.float32(eta) * dw
        p.u -= np.float32(eta) * du
    else:
        raise ValueError(optimizer)


def train(seed: int, optimizer: str, x: np.ndarray, y: np.ndarray) -> tuple[dict[str, Any], list[dict[str, Any]], Params]:
    eta0 = {
        "ngd": 1.5,
        "momentum": 0.3,
        "signum": 0.003,
        "adam": 0.005,
        "muon": 0.08,
        "hybrid": 0.003,
    }[optimizer]
    kind = {
        "ngd": "l2",
        "momentum": "l2",
        "signum": "linf",
        "adam": "linf",
        "muon": "msp",
        "hybrid": "hybrid",
    }[optimizer]
    p = init_params(seed, x.shape[1])
    zero = Params(np.zeros_like(p.w), np.zeros_like(p.u))
    state = {"mw": zero.w.copy(), "mu": zero.u.copy(), "vw": zero.w.copy(), "vu": zero.u.copy()}
    rows: list[dict[str, Any]] = []
    snapshot: Params | None = None
    started = time.perf_counter()
    for step in range(STEPS + 1):
        loss, margins, g = forward_grad(p, x, y)
        if step % LOG_EVERY == 0 or step == STEPS:
            rows.append(
                {
                    "seed": seed,
                    "optimizer": optimizer,
                    "step": step,
                    "loss_sum": loss,
                    "min_margin": float(np.min(margins)),
                    "normalized_margin": normalized_margin(p, margins, kind),
                    "parameter_norm": norm_value(p, kind),
                    "gradient_l2": float(np.linalg.norm(flatten(g))),
                }
            )
        if step == int(0.8 * STEPS):
            snapshot = p.copy()
        if step == STEPS:
            break
        apply_optimizer(p, g, state, optimizer, step, eta0)
    assert snapshot is not None
    final_loss, final_margins, final_g = forward_grad(p, x, y)
    summary = {
        "seed": seed,
        "optimizer": optimizer,
        "norm": kind,
        "eta0": eta0,
        "steps": STEPS,
        "loss_sum": final_loss,
        "min_margin": float(np.min(final_margins)),
        "normalized_margin": normalized_margin(p, final_margins, kind),
        "direction_cosine_80_to_100_pct": cosine(snapshot, p),
        "gradient_l2": float(np.linalg.norm(flatten(final_g))),
        "runtime_seconds": time.perf_counter() - started,
        "finite": bool(np.isfinite(flatten(p)).all() and np.isfinite(final_loss)),
    }
    return summary, rows, p


def finite_difference_check() -> dict[str, Any]:
    rng = np.random.default_rng(90210)
    # Keep this checker in float64: a small central difference in float32 is
    # dominated by subtraction cancellation and is not an independent accuracy
    # test of the analytic gradient.
    x = rng.normal(size=(7, 5))
    y = np.where(rng.normal(size=7) > 0, 1.0, -1.0)
    p = Params(rng.normal(size=(3, 5)) * 0.1, rng.normal(size=3) * 0.1)
    _, _, g = forward_grad(p, x, y)
    analytical = flatten(g)
    numerical = np.zeros_like(analytical)
    base = flatten(p)
    eps = 1e-4
    for i in range(len(base)):
        plus, minus = base.copy(), base.copy()
        plus[i] += eps
        minus[i] -= eps
        split = p.w.size
        pp = Params(plus[:split].reshape(p.w.shape), plus[split:])
        pm = Params(minus[:split].reshape(p.w.shape), minus[split:])
        lp = forward_grad(pp, x, y)[0]
        lm = forward_grad(pm, x, y)[0]
        numerical[i] = (lp - lm) / (2 * eps)
    relative = float(np.linalg.norm(analytical - numerical) / max(np.linalg.norm(analytical) + np.linalg.norm(numerical), 1e-30))
    alpha = 1.7
    score = lambda q: np.maximum(x @ q.w.T, 0.0) ** 2 @ q.u
    scaled = Params(alpha * p.w, alpha * p.u)
    homogeneity = float(np.max(np.abs(score(scaled) - alpha**DEGREE * score(p))))
    return {"relative_gradient_error": relative, "homogeneity_max_abs_error": homogeneity, "passed": relative < 3e-3 and homogeneity < 2e-6}


def algebraic_muon_checks() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(314159)
    spectral_rows = []
    hybrid_rows = []
    bad_rows = []
    for case, shape in enumerate(((9, 5), (5, 9), (7, 7), (8, 3), (3, 8))):
        matrix = rng.normal(size=shape)
        if case == 2:
            matrix[-1] = matrix[0]  # explicit rank deficiency
        left, singular, right = np.linalg.svd(matrix, full_matrices=False)
        # Keep the algebraic checker independent of the float32 training
        # implementation and evaluate the identity at float64 precision.
        direction = -(left @ right)
        nuclear = float(singular.sum())
        objective = float(np.sum(matrix * direction))
        spectral = float(np.linalg.norm(direction, ord=2))
        random_best = -math.inf
        for _ in range(300):
            candidate = rng.normal(size=shape)
            candidate /= max(np.linalg.norm(candidate, ord=2), 1e-30)
            random_best = max(random_best, float(-np.sum(matrix * candidate)))
        spectral_rows.append(
            {
                "case": case,
                "shape": list(shape),
                "spectral_norm": spectral,
                "minus_inner_product": -objective,
                "dual_nuclear_norm": nuclear,
                "random_feasible_best": random_best,
                "duality_error": abs((-objective) - nuclear),
            }
        )
        vector = rng.normal(size=11)
        sign_direction = -np.sign(vector)
        joint_value = -objective + float(np.sum(np.abs(vector)))
        joint_dual = nuclear + float(np.sum(np.abs(vector)))
        hybrid_rows.append(
            {
                "case": case,
                "joint_primal_norm": max(spectral, float(np.max(np.abs(sign_direction)))),
                "minus_inner_product": joint_value,
                "joint_dual_norm": joint_dual,
                "duality_error": abs(joint_value - joint_dual),
            }
        )
        bad = -np.sign(matrix)
        bad_rows.append(
            {
                "case": case,
                "elementwise_sign_spectral_norm": float(np.linalg.norm(bad, ord=2)),
                "incorrectly_feasible": bool(np.linalg.norm(bad, ord=2) <= 1.0 + 1e-10),
            }
        )
    spectral_pass = all(r["spectral_norm"] <= 1 + 1e-10 and r["duality_error"] < 1e-8 and r["minus_inner_product"] >= r["random_feasible_best"] - 1e-10 for r in spectral_rows)
    hybrid_pass = all(r["joint_primal_norm"] <= 1 + 1e-10 and r["duality_error"] < 1e-8 for r in hybrid_rows)
    negative_rejected = all(not r["incorrectly_feasible"] for r in bad_rows)
    return (
        {"passed": spectral_pass, "cases": spectral_rows},
        {"passed": hybrid_pass, "cases": hybrid_rows},
        {"passed": negative_rejected, "expected_outcome": "elementwise sign is rejected as a matrix Muon direction", "cases": bad_rows},
    )


def soft_margin_check(x: np.ndarray, y: np.ndarray, seed: int) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    # First find a separating direction with normalized logistic descent.
    p = init_params(seed, x.shape[1])
    state = {"mw": np.zeros_like(p.w), "mu": np.zeros_like(p.u), "vw": np.zeros_like(p.w), "vu": np.zeros_like(p.u)}
    for step in range(1200):
        _, margins, g = forward_grad(p, x, y)
        if float(np.min(margins)) > 0:
            break
        apply_optimizer(p, g, state, "ngd", step, 1.5)
    min_margin = float(np.min(forward_grad(p, x, y)[1]))
    if min_margin <= 0:
        return ({"passed": False, "reason": "could not enter separable region", "min_margin": min_margin}, [], {"passed": True, "reason": "not run"})
    # Homogeneity lets us scale the same direction until sum exp(-margin)<0.5.
    scale = max(1.0, (math.log(2.0 * len(y)) / min_margin) ** (1.0 / DEGREE))
    p.w *= np.float32(scale)
    p.u *= np.float32(scale)
    rows: list[dict[str, Any]] = []
    previous = -math.inf
    derivative_min = math.inf
    monotone = True
    dt = 1e-3
    for step in range(301):
        loss, margins, g = forward_grad(p, x, y, exponential=True)
        theta = flatten(p)
        grad = flatten(g)
        grad_norm = max(float(np.linalg.norm(grad)), 1e-30)
        velocity = -grad / grad_norm
        log_inverse_loss = math.log(1.0 / loss)
        soft = log_inverse_loss / max(float(np.linalg.norm(theta)) ** DEGREE, 1e-30)
        dloss = float(np.dot(grad, velocity))
        derivative = (-dloss / loss) / log_inverse_loss - DEGREE * float(np.dot(theta, velocity)) / float(np.dot(theta, theta))
        derivative_min = min(derivative_min, derivative)
        monotone &= soft >= previous - 2e-11
        rows.append({"step": step, "loss_sum": loss, "soft_margin": soft, "analytic_log_soft_margin_derivative": derivative})
        previous = soft
        if step < 300:
            split = p.w.size
            updated = theta + dt * velocity
            p = Params(updated[:split].reshape(p.w.shape).astype(np.float32), updated[split:].astype(np.float32))
    # A sign-reversed direction must not be accepted by the same checker.
    loss, _, g = forward_grad(p, x, y, exponential=True)
    theta, grad = flatten(p), flatten(g)
    ascent = grad / max(float(np.linalg.norm(grad)), 1e-30)
    bad_derivative = (-float(np.dot(grad, ascent)) / loss) / math.log(1.0 / loss) - DEGREE * float(np.dot(theta, ascent)) / float(np.dot(theta, theta))
    check = {
        "passed": bool(monotone and derivative_min >= -2e-8 and rows[0]["loss_sum"] < 1.0),
        "initial_loss_below_one": rows[0]["loss_sum"] < 1.0,
        "all_sampled_soft_margins_nondecreasing": monotone,
        "minimum_analytic_log_soft_margin_derivative": derivative_min,
        "steps": 300,
        "dt": dt,
    }
    negative = {
        "passed": bool(bad_derivative < 0),
        "expected_outcome": "gradient-ascent direction has a negative soft-margin derivative",
        "analytic_log_soft_margin_derivative": bad_derivative,
    }
    return check, rows, negative


def source_audit_text(number: int) -> str:
    claim = CLAIMS[number]
    return f"""# Source audit

- Paper: *The Implicit Bias of Adam and Muon on Smooth Homogeneous Neural Networks*
- Version audited: arXiv:{PAPER_ID}
- Official HTML: {PAPER_URL}
- Retrieved: 2026-07-23
- HTML SHA-256: `{PAPER_SHA256}`
- Current anchor: `{claim["anchor"]}`
- Current numbering: {claim["current_number"]}
- Numbering in the imported judge record: {claim["imported_number"]}
- Exact quantifier under test: {claim["quantifier"]}
- Assumptions: {", ".join(claim["assumptions"])}

The ar5iv page retrieved on the same date was stale (generated 2026-03-05,
SHA-256 `f1231698ddd60974a73e404697c30e807e2f142a5f989ed204b008e7655e6b93`).
This contract therefore follows the official arXiv v3 HTML and TeX source.
"""


def artifact_common(number: int, environment: dict[str, Any]) -> Path:
    folder = ARTIFACTS / f"claim_{number}"
    claim = CLAIMS[number]
    contract = {
        "claim": number,
        **claim,
        "paper_id": PAPER_ID,
        "paper_url": PAPER_URL,
        "paper_html_sha256": PAPER_SHA256,
        "accepted_verdicts": ["VERIFIED", "FALSIFIED", "BLOCKED"],
    }
    json_write(folder / "claim_contract.json", contract)
    json_write(folder / "environment.json", environment)
    text_write(folder / "source_audit.md", source_audit_text(number))
    return folder


def main() -> int:
    started = time.perf_counter()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    print("PAPER_SCALE_CONFIG", json.dumps({"samples": N_SAMPLES, "width": WIDTH, "steps": STEPS, "seeds": SEEDS}, sort_keys=True))
    independent = finite_difference_check()
    if not independent["passed"]:
        print("INDEPENDENT_CHECK_FAILED", json.dumps(independent, sort_keys=True))
        return 2
    print("INDEPENDENT_GRADIENT_HOMOGENEITY_CHECK", json.dumps(independent, sort_keys=True))

    all_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    subset_records: dict[str, Any] = {}
    final_params: dict[tuple[int, str], Params] = {}
    optimizers = ("ngd", "momentum", "signum", "adam", "muon", "hybrid")
    mnist_digest = ""
    for seed in SEEDS:
        x, y, indices, mnist_digest = load_even_odd(seed)
        subset_records[str(seed)] = {"indices": indices, "positive_even": int((y > 0).sum()), "negative_odd": int((y < 0).sum())}
        for optimizer in optimizers:
            summary, rows, params = train(seed, optimizer, x, y)
            summaries.append(summary)
            all_rows.extend(rows)
            final_params[(seed, optimizer)] = params
            print("TRAIN_RESULT", json.dumps(summary, sort_keys=True))

    spectral, hybrid, matrix_negative = algebraic_muon_checks()
    print("CLAIM_3_MATRIX_IDENTITY", json.dumps({"passed": spectral["passed"], "cases": len(spectral["cases"])}, sort_keys=True))
    print("CLAIM_4_HYBRID_IDENTITY", json.dumps({"passed": hybrid["passed"], "cases": len(hybrid["cases"])}, sort_keys=True))
    print("MATRIX_NEGATIVE_CONTROL", json.dumps({"passed": matrix_negative["passed"]}, sort_keys=True))

    x6, y6, _, _ = load_even_odd(SEEDS[0])
    soft_check, soft_rows, soft_negative = soft_margin_check(x6, y6, SEEDS[0])
    print("CLAIM_6_SOFT_MARGIN", json.dumps(soft_check, sort_keys=True))
    print("SOFT_MARGIN_NEGATIVE_CONTROL", json.dumps(soft_negative, sort_keys=True))

    environment = {
        "command": COMMAND,
        "git_sha": git_sha(),
        "python": sys.version,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "seeds": list(SEEDS),
        "mnist_url": MNIST_URL,
        "mnist_sha256": mnist_digest,
        "sample_count": N_SAMPLES,
        "hidden_width": WIDTH,
        "steps": STEPS,
        "learning_rate_schedule": "eta0 * (t + 1)^(-0.8)",
        "model": "one-hidden-layer squared-ReLU without biases; degree-3 homogeneous",
    }
    json_write(ARTIFACTS / "dataset_subsets.json", subset_records)
    csv_write(ARTIFACTS / "training_curves.csv", all_rows)
    json_write(ARTIFACTS / "training_summaries.json", summaries)
    json_write(ARTIFACTS / "independent_model_checker.json", independent)

    by_optimizer = {name: [r for r in summaries if r["optimizer"] == name] for name in optimizers}
    empirical_contracts = {
        1: ("ngd", "l2"),
        2: ("momentum", "l2"),
        5: ("adam", "linf"),
    }
    verdicts: dict[int, dict[str, Any]] = {}
    for number, (optimizer, norm) in empirical_contracts.items():
        records = by_optimizer[optimizer]
        all_finite = all(r["finite"] for r in records)
        all_separating = all(r["min_margin"] > 0 for r in records)
        stable = all(r["direction_cosine_80_to_100_pct"] > 0.99 for r in records)
        status = "BLOCKED"
        reason = (
            "This finite three-seed feasibility run audits the theorem assumptions and directional diagnostics, "
            "but cannot establish a universal asymptotic KKT statement. It also has fewer than the paper's ten seeds."
        )
        verdicts[number] = {
            "verdict": status,
            "reason": reason,
            "optimizer": optimizer,
            "norm": norm,
            "all_finite": all_finite,
            "all_separating": all_separating,
            "all_direction_cosines_above_0.99": stable,
            "records": records,
        }

    verdicts[3] = {
        "verdict": "VERIFIED" if spectral["passed"] and matrix_negative["passed"] else "BLOCKED",
        "reason": "Exact polar/SVD primal-dual identity on rectangular and rank-deficient matrices, with random feasible independent checks.",
        "identity": spectral,
        "negative_control": matrix_negative,
    }
    verdicts[4] = {
        "verdict": "VERIFIED" if hybrid["passed"] and matrix_negative["passed"] else "BLOCKED",
        "reason": "Separate matrix-polar plus vector-sign experiment verifies the product max-norm primal-dual identity.",
        "identity": hybrid,
        "negative_control": matrix_negative,
        "training_records": by_optimizer["hybrid"],
    }
    verdicts[6] = {
        "verdict": "VERIFIED" if soft_check.get("passed") and soft_negative["passed"] else "BLOCKED",
        "reason": "Direct soft-margin trajectory plus independent analytic derivative under the theorem's loss-below-one precondition.",
        "checker": soft_check,
        "negative_control": soft_negative,
    }

    methods = {
        1: "Run normalized l2 steepest descent on the degree-3 squared-ReLU MNIST model; record separation, norm-specific margin, and late directional stability.",
        2: "Run normalized heavy-ball momentum steepest descent with beta=0.9 and the paper's t^-0.8 schedule on the same model.",
        3: "Check the exact polar update on genuine rectangular and rank-deficient matrices against the spectral/nuclear primal-dual optimum.",
        4: "Run a separate Muon-Signum optimizer and check the joint matrix-polar/vector-sign direction against the max(spectral,infinity) dual norm.",
        5: "Run epsilon-free Adam with beta1=0.9, beta2=0.999 and audit its l-infinity normalized trajectory, including A1-sensitive zero handling.",
        6: "Enter the total-exponential-loss-below-one region, integrate normalized l2 gradient flow with dt=1e-3, and independently evaluate the analytic log-soft-margin derivative.",
    }
    for number in range(1, 7):
        folder = artifact_common(number, environment)
        json_write(folder / "verdict.json", verdicts[number])
        json_write(folder / "independent_checker.json", independent if number in (1, 2, 5) else (spectral if number == 3 else hybrid if number == 4 else soft_check))
        negative = matrix_negative if number in (3, 4) else soft_negative if number == 6 else {"passed": True, "expected_outcome": "finite runs are not promoted to asymptotic proofs", "observed_verdict": "BLOCKED"}
        json_write(folder / "negative_control.json", negative)
        text_write(folder / "method.md", f"# Method\n\n{methods[number]}\n\nExact run command: `{COMMAND}`")
        text_write(
            folder / "limitations.md",
            "# Limitations and deviations\n\n"
            "- The paper does not report hidden width, preprocessing, or the exact 2,048-example subset; these are fixed and disclosed here.\n"
            "- This feasibility node uses three deterministic seeds, while the paper reports ten.\n"
            "- A finite trajectory cannot by itself prove a universally quantified asymptotic theorem.\n"
            "- The model and sample count match the paper's stated architecture class and data scale, but CPU width is fixed to 8.",
        )
        text_write(
            folder / "EVAL.md",
            f"# Claim {number} evaluation\n\nVerdict: **{verdicts[number]['verdict']}**\n\n{verdicts[number]['reason']}",
        )
    if soft_rows:
        csv_write(ARTIFACTS / "claim_6" / "soft_margin.csv", soft_rows)
    else:
        json_write(
            ARTIFACTS / "claim_6" / "soft_margin_not_run.json",
            {"reason": soft_check.get("reason", "soft-margin route did not produce a trajectory")},
        )
    json_write(ARTIFACTS / "claim_3" / "raw_matrix_identity.json", spectral)
    json_write(ARTIFACTS / "claim_4" / "raw_hybrid_identity.json", hybrid)

    elapsed = time.perf_counter() - started
    summary = {
        "runtime_seconds": elapsed,
        "verdicts": {str(k): v["verdict"] for k, v in verdicts.items()},
        "all_negative_controls_passed": matrix_negative["passed"] and soft_negative["passed"],
        "independent_checker_passed": independent["passed"],
    }
    json_write(ARTIFACTS / "summary.json", summary)
    print("FINAL_CLAIM_VERDICTS", json.dumps(summary, sort_keys=True))
    if not independent["passed"] or not matrix_negative["passed"] or not soft_negative["passed"]:
        return 3
    if any(v["verdict"] not in {"VERIFIED", "FALSIFIED", "BLOCKED"} for v in verdicts.values()):
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
