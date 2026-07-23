"""Render dependency-free SVG figures from completed OpenResearch evidence."""
from __future__ import annotations

import csv
import html
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ROUTES = ROOT / ".openresearch" / "artifacts" / "routes"
OUT = ROOT / "reports" / "implicit-bias-reproduction" / "images"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#172033"
MUTED = "#667085"
GRID = "#d9deea"
BLUE = "#2563eb"
TEAL = "#0f766e"
AMBER = "#b45309"
RED = "#b42318"
PAPER = "#ffffff"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def svg_wrap(width: int, height: int, body: str, title: str, description: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">
<title id="title">{html.escape(title)}</title>
<desc id="desc">{html.escape(description)}</desc>
<rect width="{width}" height="{height}" fill="{PAPER}"/>
<style>
text {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; fill: {INK}; }}
.label {{ font-size: 14px; }}
.small {{ font-size: 12px; fill: {MUTED}; }}
.value {{ font-size: 13px; font-weight: 600; }}
.title {{ font-size: 18px; font-weight: 600; }}
</style>
{body}
</svg>
"""


def save(name: str, body: str, width: int, height: int, title: str, description: str) -> None:
    (OUT / name).write_text(svg_wrap(width, height, body, title, description), encoding="utf-8")


def headline() -> None:
    records = load_json(ROUTES / "attempt_3_log_domain" / "training_summaries.json")
    grouped = {name: [r["direction_cosine_to_reference"] for r in records if r["optimizer"] == name] for name in ("ngd", "momentum", "adam")}
    labels = {"ngd": "Normalized SD", "momentum": "Momentum SD", "adam": "Adam ε=0"}
    colors = {"ngd": BLUE, "momentum": TEAL, "adam": AMBER}
    left, right = 185, 820
    xmin, xmax = 0.975, 1.0
    x = lambda value: left + (value - xmin) / (xmax - xmin) * (right - left)
    body = '<text x="32" y="34" class="title">Correct KKT-direction alignment after log-domain continuation</text>'
    for tick in (0.975, 0.98, 0.985, 0.99, 0.995, 1.0):
        xx = x(tick)
        body += f'<line x1="{xx:.1f}" y1="58" x2="{xx:.1f}" y2="260" stroke="{GRID}" stroke-width="1"/>'
        body += f'<text x="{xx:.1f}" y="282" text-anchor="middle" class="small">{tick:.3f}</text>'
    threshold = x(0.995)
    body += f'<line x1="{threshold:.1f}" y1="50" x2="{threshold:.1f}" y2="260" stroke="{RED}" stroke-width="2" stroke-dasharray="5 4"/>'
    body += f'<text x="{threshold - 6:.1f}" y="52" text-anchor="end" class="small">predeclared 0.995</text>'
    for row, name in enumerate(("ngd", "momentum", "adam")):
        yy = 93 + row * 72
        values = grouped[name]
        body += f'<text x="32" y="{yy + 5}" class="label">{labels[name]}</text>'
        body += f'<line x1="{x(min(values)):.1f}" y1="{yy}" x2="{x(max(values)):.1f}" y2="{yy}" stroke="{colors[name]}" stroke-width="8" stroke-linecap="round" opacity=".28"/>'
        for index, value in enumerate(values):
            body += f'<circle cx="{x(value):.1f}" cy="{yy + (index - 1) * 9}" r="5" fill="{colors[name]}"/>'
        body += f'<text x="838" y="{yy + 5}" class="value">{min(values):.4f}–{max(values):.4f}</text>'
    body += f'<text x="32" y="308" class="small">2,048 samples · 64 parameters · 50,000 steps · three deterministic seeds · independently certified references</text>'
    save(
        "headline-kkt-alignment.svg",
        body,
        960,
        330,
        "KKT direction alignment by optimizer",
        "Normalized steepest descent exceeds the 0.995 threshold on all three seeds; momentum and Adam remain below it.",
    )


def soft_margin() -> None:
    rows = []
    with (ROUTES / "attempt_3_log_domain" / "claim_6" / "soft_margin.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    values = [(int(r["step"]), float(r["soft_margin"]), float(r["analytic_log_soft_margin_derivative"])) for r in rows]
    left, right, top, bottom = 82, 890, 56, 285
    ymin, ymax = min(v[1] for v in values), max(v[1] for v in values)
    x = lambda step: left + step / 500 * (right - left)
    y = lambda value: bottom - (value - ymin) / (ymax - ymin) * (bottom - top)
    points = " ".join(f"{x(step):.1f},{y(value):.1f}" for step, value, _ in values)
    body = '<text x="32" y="32" class="title">Claim 6: soft margin rises at every sampled gradient-flow step</text>'
    for fraction in (0, 0.25, 0.5, 0.75, 1):
        value = ymin + fraction * (ymax - ymin)
        yy = y(value)
        body += f'<line x1="{left}" y1="{yy:.1f}" x2="{right}" y2="{yy:.1f}" stroke="{GRID}"/>'
        body += f'<text x="{left - 10}" y="{yy + 4:.1f}" text-anchor="end" class="small">{value:.0f}</text>'
    body += f'<polyline points="{points}" fill="none" stroke="{BLUE}" stroke-width="3"/>'
    body += f'<circle cx="{x(0):.1f}" cy="{y(values[0][1]):.1f}" r="5" fill="{BLUE}"/>'
    body += f'<circle cx="{x(500):.1f}" cy="{y(values[-1][1]):.1f}" r="5" fill="{BLUE}"/>'
    body += f'<text x="{x(0) + 8:.1f}" y="{y(values[0][1]) - 10:.1f}" class="value">{values[0][1]:.1f}</text>'
    body += f'<text x="{x(500) - 8:.1f}" y="{y(values[-1][1]) - 10:.1f}" text-anchor="end" class="value">{values[-1][1]:.1f}</text>'
    body += f'<text x="{left}" y="310" class="small">step 0</text><text x="{right}" y="310" text-anchor="end" class="small">step 500</text>'
    body += f'<text x="32" y="342" class="small">Initial total exponential loss {float(rows[0]["loss_sum"]):.4g} &lt; 1 · minimum analytic log-derivative {min(v[2] for v in values):.3f} · reversed flow rejected</text>'
    save(
        "soft-margin-monotonicity.svg",
        body,
        960,
        365,
        "Soft-margin monotonicity",
        "The soft margin rises from 179.9 to 244.4 over 500 steps and the analytic derivative remains positive.",
    )


def matrix_identity() -> None:
    identity = load_json(ROUTES / "attempt_3_log_domain" / "claim_3" / "raw_matrix_identity.json")
    negative = load_json(ROUTES / "attempt_3_log_domain" / "claim_3" / "negative_control.json")
    body = '<text x="32" y="32" class="title">Claims 3–4: real matrix polar updates satisfy the exact norm identity</text>'
    left, base, scale = 170, 280, 48
    for index, (good, bad) in enumerate(zip(identity["cases"], negative["cases"])):
        yy = 75 + index * 49
        body += f'<text x="32" y="{yy + 5}" class="label">matrix case {index + 1}</text>'
        good_width = good["spectral_norm"] * scale
        bad_width = bad["elementwise_sign_spectral_norm"] * scale
        body += f'<rect x="{left}" y="{yy - 11}" width="{bad_width:.1f}" height="22" fill="{RED}" opacity=".16"/>'
        body += f'<rect x="{left}" y="{yy - 7}" width="{good_width:.1f}" height="14" fill="{TEAL}"/>'
        body += f'<line x1="{left + scale}" y1="{yy - 17}" x2="{left + scale}" y2="{yy + 17}" stroke="{INK}" stroke-width="1"/>'
        body += f'<text x="{left + bad_width + 8:.1f}" y="{yy + 5}" class="small">sign {bad["elementwise_sign_spectral_norm"]:.2f}</text>'
        body += f'<text x="760" y="{yy + 5}" class="small">duality error {good["duality_error"]:.1e}</text>'
    body += f'<rect x="32" y="{base + 42}" width="14" height="14" fill="{TEAL}"/><text x="54" y="{base + 54}" class="small">polar update: spectral norm = 1</text>'
    body += f'<rect x="330" y="{base + 42}" width="14" height="14" fill="{RED}" opacity=".16"/><text x="352" y="{base + 54}" class="small">elementwise sign control: infeasible (3.29–4.73)</text>'
    save(
        "matrix-polar-identity.svg",
        body,
        960,
        355,
        "Matrix Muon polar identity and negative control",
        "Five genuine rectangular or rank-deficient matrices achieve spectral norm one and machine-precision duality, while elementwise sign updates violate feasibility.",
    )


def route_progression() -> None:
    attempt1 = load_json(ROUTES / "attempt_1_mnist" / "training_summaries.json")
    attempt2 = load_json(ROUTES / "attempt_2_cubic" / "training_summaries.json")
    attempt3 = load_json(ROUTES / "attempt_3_log_domain" / "training_summaries.json")
    body = '<text x="32" y="32" class="title">Three routes changed the conclusion without changing the acceptance rule</text>'
    names = (("ngd", "Normalized SD", BLUE), ("momentum", "Momentum SD", TEAL), ("adam", "Adam ε=0", AMBER))
    # Left: the paper-data feasibility route never separated.
    body += '<text x="32" y="66" class="label">Route 1 · MNIST width-8 feasibility</text>'
    for index, (key, label, color) in enumerate(names):
        vals = [r["min_margin"] for r in attempt1 if r["optimizer"] == key]
        yy = 99 + index * 40
        body += f'<text x="32" y="{yy + 5}" class="small">{label}</text>'
        body += f'<rect x="150" y="{yy - 9}" width="{min(210, abs(min(vals)) * 22):.1f}" height="18" fill="{color}" opacity=".45"/>'
        body += f'<text x="370" y="{yy + 5}" class="value">{min(vals):.2f} to {max(vals):.2f}</text>'
    body += '<text x="32" y="230" class="small">All minimum margins were negative → asymptotic assumptions not reached.</text>'
    # Right: ordinary arithmetic versus log-domain continuation.
    body += '<text x="500" y="66" class="label">Routes 2–3 · cosine to certified KKT reference</text>'
    x = lambda value: 610 + (value - 0.96) / 0.04 * 285
    for tick in (0.96, 0.98, 0.995, 1.0):
        xx = x(tick)
        body += f'<line x1="{xx:.1f}" y1="78" x2="{xx:.1f}" y2="228" stroke="{GRID}"/>'
        body += f'<text x="{xx:.1f}" y="250" text-anchor="middle" class="small">{tick:.3f}</text>'
    for index, (key, label, color) in enumerate(names):
        yy = 105 + index * 52
        v2 = sum(r["direction_cosine_to_reference"] for r in attempt2 if r["optimizer"] == key) / 3
        v3 = sum(r["direction_cosine_to_reference"] for r in attempt3 if r["optimizer"] == key) / 3
        body += f'<text x="500" y="{yy + 5}" class="small">{label}</text>'
        body += f'<line x1="{x(v2):.1f}" y1="{yy}" x2="{x(v3):.1f}" y2="{yy}" stroke="{color}" stroke-width="3"/>'
        body += f'<circle cx="{x(v2):.1f}" cy="{yy}" r="5" fill="{PAPER}" stroke="{color}" stroke-width="2"/>'
        body += f'<circle cx="{x(v3):.1f}" cy="{yy}" r="5" fill="{color}"/>'
    body += '<text x="500" y="278" class="small">○ ordinary float arithmetic   ● exact log-domain recurrence</text>'
    save(
        "route-progression.svg",
        body,
        960,
        305,
        "Evidence progression across three routes",
        "The MNIST feasibility model never separated. Certified cubic references revealed underflow, and log-domain continuation moved normalized steepest descent above the fixed threshold.",
    )


headline()
soft_margin()
matrix_identity()
route_progression()
print(f"wrote 4 SVG figures to {OUT}")
