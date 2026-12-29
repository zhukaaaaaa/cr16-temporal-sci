"""Validate the exported sequence metrics and regenerate both SVG figures."""
import csv
from html import escape
from math import isclose
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
INK, MUTED, POS, NEG = "#142c43", "#496579", "#00796e", "#be452d"


def start(height):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 {height}" width="960" height="{height}">',
            '<rect width="100%" height="100%" fill="#f6f9fb"/>']


def label(svg, x, y, value, size=16, color=INK, anchor="start", weight=400):
    svg.append(f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" '
               f'font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(value)}</text>')


def save(svg, name):
    (ROOT / name).write_text("\n".join(svg + ["</svg>"]) + "\n", encoding="utf-8")


def architecture():
    svg = start(238)
    label(svg, 26, 35, "One coded exposure to 16 reconstructed frames", 23, weight=700)
    stages = [("Baseline", "Repeat y / Σφ", "16 frames"),
              ("3D CNN", "Stack baseline + masks", "3 residual blocks"),
              ("Projection", "Remove component", "along the mask vector"),
              ("Reconstruction", "Add correction", "to the baseline")]
    for i, (title, a, b) in enumerate(stages):
        x = 126 + 236 * i
        svg.append(f'<rect x="{x-103}" y="61" width="206" height="108" rx="8" fill="#e1efef"/>')
        label(svg, x, 91, title, 18, POS, "middle", 700)
        label(svg, x, 121, a, 16, INK, "middle")
        label(svg, x, 144, b, 16, INK, "middle")
        if i < 3:
            label(svg, x+118, 122, "→", 22, MUTED, "middle")
    label(svg, 26, 210, "Consistency check   /   Reapplying the masks to the output should recover the input measurement.", 16, MUTED)
    save(svg, "architecture.svg")


def report():
    with (ROOT / "validation.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len({r["sequence"] for r in rows}) == len(rows) == 18
    for r in rows:
        gain = float(r["temporal_global_psnr_db"]) - float(r["baseline_global_psnr_db"])
        assert isclose(gain, float(r["psnr_gain_db"]), abs_tol=1e-8)
    rows.sort(key=lambda r: float(r["psnr_gain_db"]), reverse=True)
    count = sum(int(r["windows"]) for r in rows)
    print(f"{count} windows across {len(rows)} sequences")
    svg = start(704)
    label(svg, 26, 38, "Change from the repeated-frame baseline", 24, weight=700)
    label(svg, 26, 68, "DAVIS validation   /   Each row represents one sequence. Positive values indicate improvement.", 16, MUTED)
    for key, title, center, scale, digits in [
        ("psnr_gain_db", "Global PSNR (dB)", 410, 48, 2),
        ("ssim_change", "Mean frame SSIM", 780, 1200, 3),
    ]:
        values = [float(r[key]) for r in rows]
        print(title, sum(v > 0 for v in values), "gains, median", median(values))
        label(svg, center-186, 111, title, 17, weight=700)
        svg.append(f'<path d="M{center} 124 v540" stroke="#8196a4"/>')
        for i, (r, v) in enumerate(zip(rows, values)):
            y = 140 + i*30
            if digits == 2:
                label(svg, 26, y+5, r["sequence"])
            color = POS if v > 0 else NEG
            x = center + min(0, v*scale)
            svg.append(f'<rect x="{x:.2f}" y="{y-7}" width="{abs(v*scale):.2f}" height="14" rx="2" fill="{color}"/>')
            label(svg, center+138, y+5, f"{v:+.{digits}f}", 16, color, "end", 700)
    save(svg, "validation.svg")


if __name__ == "__main__":
    architecture()
    report()
