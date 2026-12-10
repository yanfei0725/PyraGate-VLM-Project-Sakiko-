#!/usr/bin/env python3
"""Generate loss-frontier A/B figures from REAL measured data in data/nsp_hv_ab.json.
No synthetic numbers. Same constructivist SVG style as make_ab_charts.py.
Run: python docs/make_loss_ab_charts.py
"""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1]
D = R / "data"
A = R / "assets"
A.mkdir(exist_ok=True)
ab = json.loads((D / "nsp_hv_ab.json").read_text(encoding="utf-8"))

IV = "#E8DFCA"; RED = "#B92727"; BLK = "#171717"; GRY = "#77766F"; BR = "#D3B45C"; PAP = "#F2EBDC"
STAMP = "SXPL · real data · 2026-12-09"


def svg(w, h, title, sub):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" font-family="Segoe UI, Microsoft YaHei, sans-serif">',
            f'<rect width="{w}" height="{h}" fill="{IV}"/>',
            f'<text x="30" y="38" font-size="19" font-weight="700" fill="{BLK}">{title}</text>',
            f'<text x="30" y="58" font-size="12" fill="{RED}">{sub}</text>',
            f'<text x="{w-24}" y="38" font-size="10" text-anchor="end" fill="{GRY}">{STAMP}</text>']


def save(p, name):
    p.append('</svg>')
    (A / name).write_text("\n".join(p), encoding="utf-8")
    print("[chart]", name)


# ---- 1) per-step gnorm A/B (11 real logged points) ----
g = ab["per_step_gnorm"]
steps, a, b, sig = g["step"], g["A_new"], g["B_rollback"], g["sigma_mean"]
p = svg(900, 440, "NSPH-V+f-loss vs old MSE: per-step gradient norm",
        "20-step single-variable A/B; 11 points; lower gnorm = more stable optimization")
x0, y0, pw, ph = 72, 90, 760, 290
ymax = 18.0
for i in range(6):
    y = y0 + ph * i / 5
    p.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x0+pw}" y2="{y:.1f}" stroke="#B9AF98" opacity="0.5"/>')
    p.append(f'<text x="{x0-8}" y="{y+4:.1f}" font-size="10" text-anchor="end" fill="{GRY}">{ymax*(5-i)/5:.0f}</text>')
p.append(f'<line x1="{x0}" y1="{y0+ph}" x2="{x0+pw}" y2="{y0+ph}" stroke="{BLK}" stroke-width="1.5"/>')
lo, hi = min(steps), max(steps)
def px(s): return x0 + (s - lo) / (hi - lo) * pw
def py(v): return y0 + ph - v / ymax * ph
def path(vals, color, dash=""):
    d = " ".join(f"{'M' if i==0 else 'L'}{px(s):.1f},{py(v):.1f}" for i,(s,v) in enumerate(zip(steps, vals)))
    p.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2.6"{dash}/>')
    for s, v in zip(steps, vals):
        p.append(f'<circle cx="{px(s):.1f}" cy="{py(v):.1f}" r="3" fill="{color}"/>')
path(b, BLK)
path(a, RED)
# sigma shading (high noise bands)
for s, v in zip(steps, sig):
    if v >= 0.7:
        p.append(f'<rect x="{px(s)-4:.1f}" y="{y0}" width="8" height="{ph}" fill="{BR}" opacity="0.22"/>')
p.append(f'<rect x="{x0+8}" y="{y0+10}" width="14" height="4" fill="{RED}"/><text x="{x0+28}" y="{y0+16}" font-size="12" fill="{BLK}">New NSPH-V + f-loss</text>')
p.append(f'<rect x="{x0+8}" y="{y0+30}" width="14" height="4" fill="{BLK}"/><text x="{x0+28}" y="{y0+36}" font-size="12" fill="{BLK}">Old bare MSE (rollback)</text>')
p.append(f'<rect x="{x0+8}" y="{y0+50}" width="14" height="10" fill="{BR}" opacity="0.35"/><text x="{x0+28}" y="{y0+58}" font-size="11" fill="{GRY}">high-noise step (sigma ≥ 0.7)</text>')
p.append(f'<text x="{x0+pw/2:.0f}" y="{y0+ph+24}" font-size="11" text-anchor="middle" fill="{BLK}">training step</text>')
p.append(f'<text x="16" y="{y0+ph/2:.0f}" font-size="11" fill="{BLK}" transform="rotate(-90 16 {y0+ph/2:.0f})" text-anchor="middle">grad norm</text>')
p.append(f'<text x="{x0}" y="{y0+ph+48}" font-size="11" fill="{GRY}">steady-state median: 8.556 vs 10.196  (−16.1%); prediction cos 0.7112 vs 0.7131 (parity)</text>')
save(p, "chart_loss_ab_gnorm_steps.svg")


# ---- 2) steady-state metric comparison bars ----
r = ab["results_steady_state_median"]
rows = [
    ("grad norm ↓", r["gnorm"]["A_new"], r["gnorm"]["B_rollback"], "8.556 vs 10.196"),
    ("cos ↑", r["cos_prediction"]["A_new"], r["cos_prediction"]["B_rollback"], "0.7112 vs 0.7131"),
    ("step time s ↓", r["step_time_s"]["A_new"], r["step_time_s"]["B_rollback"], "11.06 vs 11.15"),
]
p = svg(880, 360, "Steady-state A/B summary | 稳态对照汇总",
        "median of 9 steady points (cold start + save point dropped); only variable = loss objective")
for i, (name, va, vb, txt) in enumerate(rows):
    y = 100 + i * 78
    p.append(f'<text x="30" y="{y}" font-size="14" font-weight="700" fill="{BLK}">{name}</text>')
    base = 560
    mx = max(va, vb) * 1.15
    wa, wb = (va / mx) * base, (vb / mx) * base
    p.append(f'<rect x="180" y="{y-20}" width="{wa:.1f}" height="20" fill="{RED}"/>')
    p.append(f'<text x="{180+wa+8:.1f}" y="{y-5}" font-size="11" fill="{RED}">{va}</text>')
    p.append(f'<rect x="180" y="{y+6}" width="{wb:.1f}" height="20" fill="{GRY}"/>')
    p.append(f'<text x="{180+wb+8:.1f}" y="{y+21}" font-size="11" fill="{GRY}">{vb}</text>')
    p.append(f'<text x="760" y="{y+34}" font-size="10" fill="{GRY}">{txt}</text>')
p.append(f'<text x="30" y="340" font-size="11" fill="{RED}">red = new objective; gray = rollback. peak memory 16.5 GB both; 0 OOM/0 NaN/0 skipped both.</text>')
save(p, "chart_loss_ab_steady.svg")


# ---- 3) noise adaptation (real w(t) / Huber values) ----
m = ab["mechanism_evidence"]
hi, lo = m["high_noise_sigma_0p899"], m["low_noise_sigma_0p200"]
p = svg(880, 340, "Noise-adaptive loss weight and Pseudo-Huber | 噪声自适应",
        "w(t)=clip(gamma/(SNR+gamma),0.25,1); measured at sigma 0.899 vs 0.200")
for i, (tag, d) in enumerate((("high noise  sigma≈0.899", hi), ("low noise  sigma≈0.200", lo))):
    y = 110 + i * 105
    p.append(f'<text x="40" y="{y}" font-size="15" font-weight="700" fill="{BLK}">{tag}</text>')
    p.append(f'<text x="300" y="{y}" font-size="12" fill="{BLK}">w(t) = {d["w"]}</text>')
    p.append(f'<text x="560" y="{y}" font-size="12" fill="{BLK}">Huber = {d["huber"]}</text>')
    p.append(f'<rect x="300" y="{y+12}" width="{d["w"]*400:.0f}" height="18" fill="{RED}"/>')
    p.append(f'<rect x="560" y="{y+12}" width="{d["huber"]*400:.0f}" height="18" fill="{BR}"/>')
p.append(f'<text x="40" y="320" font-size="11" fill="{GRY}">scale EMA (nsS) persisted: {m["scale_EMA_nsS"]}; target-only statistics, 8 sigma bins, decay 0.99.</text>')
save(p, "chart_loss_noise_adapt.svg")

print("[done] all figures from real data/nsp_hv_ab.json")
