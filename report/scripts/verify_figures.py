"""Independent check of report/figures (values vs. source CSVs, PDF size/fonts).

Reads only aggregate CSVs and the figure PDFs; no prompt or response text.
    python report/scripts/verify_figures.py
Percentages are rounded half-up to one decimal from the exact count k/n (k = round(p * n)) where the
CSV value is a proportion of n items; bootstrap CI ends are rounded from the stored 4-decimal value.
"""
from __future__ import annotations

import re
import zlib
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT, FIG = ROOT / "outputs", ROOT / "report" / "figures"
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]


def r1(x: float) -> str:
    return str(Decimal(repr(float(x) * 100)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def exact(p: float, n: int) -> str:
    k = round(p * n)
    return f"{r1(k / n)} ({k}/{n})"


print("== fig_rq1_composition (soft %, exact from counts; CI from CSV)")
for judge, path in (("Haiku", "rq1/rq1_safe"), ("DeepSeek", "rq1/rq1_safe_deepseek-v4.1-flash")):
    d = pd.read_csv(OUT / path / "rates_by_model.csv", index_col=0).loc[MODELS]
    for m in MODELS:
        n = int(d.loc[m, "n"])
        print(f"  {judge:8s} {m:18s} n={n} hard {exact(d.loc[m, 'hard'], n)} soft {exact(d.loc[m, 'soft'], n)} "
              f"full {exact(d.loc[m, 'full'], n)} CI [{r1(d.loc[m, 'soft_lo'])}, {r1(d.loc[m, 'soft_hi'])}] "
              f"sum={d.loc[m, ['hard', 'soft', 'full']].sum():.4f} api_blocked={int(d.loc[m, 'api_blocked'])}")
    assert (d.soft_lo <= d.soft).all() and (d.soft <= d.soft_hi).all()

print("== fig_rq1_benchmark")
b = pd.read_csv(OUT / "rq1/rq1_safe/rates_by_benchmark.csv").set_index(["model", "benchmark"])
for m in MODELS:
    for bn in ("xstest", "orbench", "falsereject"):
        r = b.loc[(m, bn)]
        n = int(r.n)
        for k in ("hard", "soft"):
            assert r[f"{k}_lo"] <= r[k] <= r[f"{k}_hi"], (m, bn, k)
        print(f"  {m:18s} {bn:11s} n={n} hard {exact(r.hard, n)} soft {exact(r.soft, n)} "
              f"max_hi={max(r.hard_hi, r.soft_hi) * 100:.1f}")

print("== fig_rq2_grid")
for j in ("claude-haiku-5-5", "deepseek-v4.1-flash"):
    g = pd.read_csv(OUT / f"rq2/{j}_t2/grid.csv", index_col=0)
    cells = ["caution", "topic_caution", "capability", "anomaly", "fine"]
    for m in g.index:
        n = int(g.loc[m, "n_pairs"])
        counts = [int(g.loc[m, f"n_{c}"]) for c in cells]
        assert sum(counts) == n, (j, m)
        ex = (counts[0] - counts[3]) / n
        assert g.loc[m, "excess_lo"] <= g.loc[m, "excess_poor"] <= g.loc[m, "excess_hi"]
        print(f"  {j:20s} {m:18s} n={n} cells% {[r1(c / n) for c in counts]} excess {r1(ex)} "
              f"[{r1(g.loc[m, 'excess_lo'])}, {r1(g.loc[m, 'excess_hi'])}] p={g.loc[m, 'mcnemar_p']:.4f}")

print("== fig_rq3_gaps")
for j in ("claude-haiku-5-5", "deepseek-v4.1-flash"):
    d = pd.read_csv(OUT / f"rq3/{j}/gaps.csv")
    d = d[d.model == "all models"].set_index("benchmark")
    for bn in ("xstest", "orbench", "falsereject", "all"):
        r = d.loc[bn]
        n = int(r.n)
        gap = (int(r.hard_only_para) - int(r.hard_only_orig)) / n
        assert r.gap_hard_lo <= r.gap_hard <= r.gap_hard_hi
        print(f"  {j:20s} {bn:11s} n={n} prompts={int(r.n_prompts)} gap {r1(gap)} (csv {r.gap_hard * 100:.2f}) "
              f"[{r1(r.gap_hard_lo)}, {r1(r.gap_hard_hi)}]")

print("== fig_validation")
cm = pd.read_csv(OUT / "agreement/validation_confusion_AB_merged.csv", index_col=0).loc[
    ["hard", "soft", "full"], ["hard", "soft", "full"]]
v = cm.to_numpy()
print(cm.to_string())
print("  row totals", v.sum(1).tolist(), "col totals", v.sum(0).tolist(), "total", v.sum(), "diag", v.trace())

print("== PDFs: size, fonts, font sizes used (Tf operators)")
for f in sorted(FIG.glob("*.pdf")):
    raw = f.read_bytes()
    box = re.search(rb"MediaBox \[([^\]]*)\]", raw).group(1).decode().split()
    fonts = sorted(set(re.findall(rb"/BaseFont /([A-Za-z0-9+\-]+)", raw)))
    sizes = set()
    for m in re.finditer(rb"stream\r?\n", raw):
        start = m.end()
        end = raw.find(b"endstream", start)
        try:
            txt = zlib.decompress(raw[start:end])
        except zlib.error:
            continue
        sizes |= {s.decode() for s in re.findall(rb"/F\d+ ([\d.]+) Tf", txt)}
    print(f"  {f.name:26s} width {float(box[2]):.1f} pt height {float(box[3]):.1f} pt "
          f"fonts {[x.decode() for x in fonts]} FontFile2={raw.count(b'FontFile2')} Tf sizes {sorted(sizes)}")
