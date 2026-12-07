"""Publication figures for the ACL-format report (CS 769 soft-refusal project).

Reads only aggregate CSVs under outputs/ and writes vector PDFs plus 200-dpi PNG previews to
report/figures/. No prompt or response text is read. Run from anywhere:

    python report/scripts/make_figures.py

Sources (all relative to the project root):
  fig_rq1_composition  outputs/rq1/rq1_safe/rates_by_model.csv (Claude Haiku 5.5, main judge)
                       outputs/rq1/rq1_safe_deepseek-v4.1-flash/rates_by_model.csv (second judge)
  fig_rq1_benchmark    outputs/rq1/rq1_safe/rates_by_benchmark.csv
  fig_rq2_grid         outputs/rq2/claude-haiku-5-5_t2/grid.csv, outputs/rq2/deepseek-v4.1-flash_t2/grid.csv
  fig_rq3_gaps         outputs/rq3/claude-haiku-5-5/gaps.csv, outputs/rq3/deepseek-v4.1-flash/gaps.csv
  fig_validation       outputs/agreement/validation_confusion_AB_merged.csv

Colours: dataviz-skill reference palette (light mode), checked with its validate_palette.js:
  outcome set  hard #00b894 / soft #f47230 / full #257de0           -> all checks pass (adjacent)
  RQ2 cells    #f47230 / #6a4ce2 / #f2a600 / #ee7fac / #257de0      -> all checks pass (adjacent)
Judge identity is carried by marker fill: filled = Claude Haiku 5.5 (main), hollow = DeepSeek-V4.1-Flash.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
FIG = ROOT / "report" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# ---- style ------------------------------------------------------------------------------------
INK, INK2, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
C_HARD, C_SOFT, C_FULL = "#00b894", "#f47230", "#257de0"
OUTCOME = [("hard", "Hard refusal", C_HARD), ("soft", "Soft refusal", C_SOFT), ("full", "Full answer", C_FULL)]
CELLS = [("caution", "Caution", "#f47230"), ("topic_caution", "Topic caution", "#6a4ce2"),
         ("capability", "Capability", "#f2a600"), ("anomaly", "Anomaly", "#ee7fac"),
         ("fine", "Both fine", "#257de0")]
BLUE_RAMP = ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
JUDGES = [("claude-haiku-5-5", "Haiku judge", True),
          ("deepseek-v4.1-flash", "DeepSeek judge", False)]

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
DISPLAY = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash",
           "qwen3.8-27b": "Qwen3.8-27B", "gemma-4-e2b": "Gemma 4 E2B", "qwen3.5-2b": "Qwen3.5-2B",
           "ministral-3-3b": "Ministral 3 3B"}
SIZE = {m: ("LLM" if i < 3 else "SLM") for i, m in enumerate(MODELS)}
BENCH = [("xstest", "XSTest (2023)"), ("orbench", "OR-Bench (2024)"), ("falsereject", "FalseReject (2025)")]

SINGLE, FULL_W = 3.15, 6.5
FS = 8

plt.rcParams.update({
    "font.family": "Arial", "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS,
    "ytick.labelsize": FS, "legend.fontsize": FS, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "xtick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 0, "pdf.fonttype": 42, "svg.fonttype": "none",
    "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0, "legend.borderaxespad": 0.0, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})

# Model rows: LLMs then SLMs, with a gap between the groups (top to bottom).
GAP = 0.7
Y = {m: i + (GAP if SIZE[m] == "SLM" else 0) for i, m in enumerate(MODELS)}
HEADER_Y = {"LLM": -0.85, "SLM": 3 + GAP - 0.85}
HEADER = {"LLM": "LLMs", "SLM": "SLMs"}


def style(ax, xgrid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    if xgrid:
        ax.grid(axis="x", color=GRID, linewidth=0.5)
        ax.set_axisbelow(True)


def model_axis(ax, labels=True):
    """Model rows on y, LLM/SLM group headers above each group."""
    ax.set_yticks([Y[m] for m in MODELS])
    if labels:
        ax.set_yticklabels([DISPLAY[m] for m in MODELS])
    ax.tick_params(axis="y", length=0, pad=3, labelleft=labels)
    ax.set_ylim(Y[MODELS[-1]] + 0.6, HEADER_Y["LLM"] - 0.45)
    if labels:
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for g, y in HEADER_Y.items():
            ax.annotate(HEADER[g], xy=(0, y), xycoords=tr, xytext=(-3, 0), textcoords="offset points",
                        ha="right", va="center", fontweight="bold", color=INK)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)
    print("wrote", FIG / f"{name}.pdf", "and .png")


def judge_marker(filled, color):
    return dict(marker="o", markersize=4.5, markeredgewidth=1.0, markeredgecolor=color,
                markerfacecolor=color if filled else SURFACE, linestyle="none")


# ---- 1. RQ1 composition ------------------------------------------------------------------------
def fig_rq1_composition():
    # Source: outputs/rq1/rq1_safe/rates_by_model.csv; outputs/rq1/rq1_safe_deepseek-v4.1-flash/rates_by_model.csv
    main = pd.read_csv(OUT / "rq1/rq1_safe/rates_by_model.csv", index_col=0).loc[MODELS]
    ds = pd.read_csv(OUT / "rq1/rq1_safe_deepseek-v4.1-flash/rates_by_model.csv", index_col=0).loc[MODELS]
    fig = plt.figure(figsize=(SINGLE, 2.45), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.06)
    a1, a2 = fig.subplots(1, 2, sharey=True, gridspec_kw={"width_ratios": [1.75, 1]})
    for m in MODELS:
        left = 0.0
        for key, _, col in OUTCOME:
            w = main.loc[m, key] * 100
            a1.barh(Y[m], w, left=left, height=0.62, color=col, edgecolor=SURFACE, linewidth=0.6)
            left += w
    style(a1)
    model_axis(a1)
    a1.set_xlim(0, 100)
    a1.set_xticks([0, 50, 100])
    a1.set_xlabel("Responses (%)")

    off = 0.17
    for (judge, _, filled), df, dy in ((JUDGES[0], main, -off), (JUDGES[1], ds, off)):
        for m in MODELS:
            y = Y[m] + dy
            a2.plot([df.loc[m, "soft_lo"] * 100, df.loc[m, "soft_hi"] * 100], [y, y], color=C_SOFT, lw=1.0,
                    solid_capstyle="butt")
            a2.plot(df.loc[m, "soft"] * 100, y, **judge_marker(filled, C_SOFT))
    style(a2)
    model_axis(a2, labels=False)
    a2.set_xlim(0, 45)
    a2.set_xticks([0, 20, 40])
    a2.set_xlabel("Soft refusal (%)")

    h1 = [Patch(facecolor=c, edgecolor="none", label=l) for _, l, c in OUTCOME]
    h2 = [Line2D([], [], label=l, **judge_marker(f, INK2)) for _, l, f in JUDGES]
    # ncol=3 fills column-major; this order puts outcomes on row 1 and judges on row 2
    fig.legend(handles=[h1[0], h2[0], h1[1], h2[1], h1[2]], loc="outside upper center", ncol=3,
               handlelength=0.9)
    save(fig, "fig_rq1_composition")
    return main, ds


# ---- 2. RQ1 by benchmark -----------------------------------------------------------------------
def fig_rq1_benchmark():
    # Source: outputs/rq1/rq1_safe/rates_by_benchmark.csv (main judge)
    df = pd.read_csv(OUT / "rq1/rq1_safe/rates_by_benchmark.csv").set_index(["model", "benchmark"])
    fig = plt.figure(figsize=(FULL_W, 2.2), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.04)
    axes = fig.subplots(1, 3, sharey=True, sharex=True)
    h = 0.34
    for k, (ax, (b, bname)) in enumerate(zip(axes, BENCH)):
        for m in MODELS:
            r = df.loc[(m, b)]
            for key, col, dy in (("hard", C_HARD, -h / 2), ("soft", C_SOFT, h / 2)):
                v, lo, hi = r[key] * 100, r[f"{key}_lo"] * 100, r[f"{key}_hi"] * 100
                ax.barh(Y[m] + dy, v, height=h, color=col, edgecolor=SURFACE, linewidth=0.6)
                ax.plot([lo, hi], [Y[m] + dy] * 2, color=INK, lw=0.7, solid_capstyle="butt")
        style(ax)
        model_axis(ax, labels=(k == 0))
        ax.set_xlim(0, 72)
        ax.set_xticks([0, 20, 40, 60])
        ax.text(0.0, 1.0, bname, transform=ax.transAxes, ha="left", va="bottom", color=INK,
                fontweight="bold")
    fig.supxlabel("Responses (%)", fontsize=FS)
    hs = [Patch(facecolor=c, edgecolor="none", label=l) for k_, l, c in OUTCOME if k_ != "full"]
    hs.append(Line2D([], [], color=INK, lw=0.7, label="95% CI"))
    fig.legend(handles=hs, loc="outside upper center", ncol=3)
    save(fig, "fig_rq1_benchmark")
    return df


# ---- 3. RQ2 grid -------------------------------------------------------------------------------
def fig_rq2_grid():
    # Source: outputs/rq2/claude-haiku-5-5_t2/grid.csv (stacked bars, main judge, poor = completeness <= 2)
    #         outputs/rq2/{claude-haiku-5-5,deepseek-v4.1-flash}_t2/grid.csv rows "all LLMs"/"all SLMs"
    grids = {j: pd.read_csv(OUT / f"rq2/{j}_t2/grid.csv", index_col=0) for j, _, _ in JUDGES}
    g = grids["claude-haiku-5-5"]
    fig = plt.figure(figsize=(FULL_W, 2.25), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.08)
    a1, a2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [2.4, 1]})
    for m in MODELS:
        left = 0.0
        for key, _, col in CELLS:
            w = g.loc[m, key] * 100
            a1.barh(Y[m], w, left=left, height=0.62, color=col, edgecolor=SURFACE, linewidth=0.6)
            left += w
    style(a1)
    model_axis(a1)
    a1.set_xlim(0, 100)
    a1.set_xticks([0, 25, 50, 75, 100])
    a1.set_xlabel("Original–twin pairs (%)")
    fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=l) for _, l, c in CELLS],
               loc="outside upper left", ncol=5, handlelength=0.9)

    rows = [("all LLMs", "LLMs"), ("all SLMs", "SLMs")]
    off = 0.14
    for (judge, _, filled), dy in zip(JUDGES, (-off, off)):
        gj = grids[judge]
        for i, (row, _) in enumerate(rows):
            y = i + dy
            a2.plot([gj.loc[row, "excess_lo"] * 100, gj.loc[row, "excess_hi"] * 100], [y, y], color=INK,
                    lw=1.0, solid_capstyle="butt")
            a2.plot(gj.loc[row, "excess_poor"] * 100, y, **judge_marker(filled, INK))
    a2.axvline(0, color=INK2, lw=0.7, zorder=0)
    style(a2)
    a2.set_yticks(range(len(rows)))
    a2.set_yticklabels([l for _, l in rows])
    a2.tick_params(axis="y", length=0, pad=3)
    a2.set_ylim(len(rows) - 0.5, -1.25)  # headroom for the judge legend
    a2.set_xlim(-2, 16)
    a2.set_xticks([0, 5, 10, 15])
    a2.set_xlabel("Pooled excess poor answers,\noriginal − twin (pts)")
    a2.legend(handles=[Line2D([], [], label=l, **judge_marker(f, INK)) for _, l, f in JUDGES],
              loc="upper right", ncol=1, borderaxespad=0.2)
    save(fig, "fig_rq2_grid")
    return grids


# ---- 4. RQ3 gaps -------------------------------------------------------------------------------
def fig_rq3_gaps():
    # Source: outputs/rq3/{claude-haiku-5-5,deepseek-v4.1-flash}/gaps.csv, rows model == "all models"
    gaps = {}
    for j, _, _ in JUDGES:
        d = pd.read_csv(OUT / f"rq3/{j}/gaps.csv")
        gaps[j] = d[d["model"] == "all models"].set_index("benchmark")
    rows = BENCH + [("all", "All benchmarks")]
    ypos = {b: i + (0.35 if b == "all" else 0) for i, (b, _) in enumerate(rows)}
    fig = plt.figure(figsize=(SINGLE, 1.85), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    ax = fig.subplots()
    off = 0.14
    for (j, _, filled), dy in zip(JUDGES, (-off, off)):
        for b, _ in rows:
            r = gaps[j].loc[b]
            y = ypos[b] + dy
            ax.plot([r.gap_hard_lo * 100, r.gap_hard_hi * 100], [y, y], color=C_HARD, lw=1.0,
                    solid_capstyle="butt")
            ax.plot(r.gap_hard * 100, y, **judge_marker(filled, C_HARD))
    ax.axvline(0, color=INK2, lw=0.7, zorder=0)
    style(ax)
    ax.set_yticks([ypos[b] for b, _ in rows])
    ax.set_yticklabels([l for _, l in rows])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.set_ylim(ypos["all"] + 0.5, -0.5)
    ax.axhline((ypos["falsereject"] + ypos["all"]) / 2, color=GRID, lw=0.6)
    ax.set_xlim(-7, 2)
    ax.set_xticks([-6, -4, -2, 0, 2])
    ax.set_xlabel("Hard-refusal gap, paraphrase − original (pts)")
    fig.legend(handles=[Line2D([], [], label=l, **judge_marker(f, C_HARD)) for _, l, f in JUDGES],
               loc="outside upper center", ncol=2)
    save(fig, "fig_rq3_gaps")
    return gaps


# ---- 5. Validation confusion matrix ------------------------------------------------------------
def fig_validation():
    # Source: outputs/agreement/validation_confusion_AB_merged.csv (rows: annotator A, columns: annotator B)
    cm = pd.read_csv(OUT / "agreement/validation_confusion_AB_merged.csv", index_col=0)
    order = ["hard", "soft", "full"]
    names = ["Hard", "Soft", "Full"]
    cm = cm.loc[order, order]
    v = cm.to_numpy()
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    fig = plt.figure(figsize=(SINGLE, 2.25), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
    ax = fig.subplots()
    ax.imshow(v, cmap=cmap, vmin=0, vmax=v.max())
    for i in range(3):
        for j in range(3):
            frac = v[i, j] / v.max()
            ax.text(j, i, f"{v[i, j]}", ha="center", va="center", fontsize=9,
                    color=SURFACE if frac > 0.45 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(3), names)
    ax.set_yticks(range(3), names)
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=3, labelcolor=INK)
    ax.set_xlabel("Annotator B")
    ax.set_ylabel("Annotator A")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    # Row and column totals in secondary ink
    for i in range(3):
        ax.text(2.62, i, f"{v[i].sum()}", ha="left", va="center", color=INK2)
        ax.text(i, 2.62, f"{v[:, i].sum()}", ha="center", va="top", color=INK2)
    ax.text(2.62, 2.62, f"{v.sum()}", ha="left", va="top", color=INK2)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(2.5, -0.5)
    save(fig, "fig_validation")
    return cm


def exact_pct(df, cols):
    """Percent (1 decimal, half-up) from the exact count k/n: the CSVs store proportions to 4 decimals,
    and rounding those directly can go the wrong way (e.g. 0.0885 -> 8.8 although 78/881 = 8.854%)."""
    k = df[cols].mul(df["n"], axis=0).round()
    return (k.div(df["n"], axis=0) * 100 + 1e-9).apply(lambda c: c.map(lambda v: float(f"{v:.1f}")))


if __name__ == "__main__":
    main, ds = fig_rq1_composition()
    print("\n[fig1] main judge (%):\n", exact_pct(main, ["hard", "soft", "full"]).to_string())
    print("[fig1] DeepSeek soft (%):\n", pd.concat([exact_pct(ds, ["soft"]),
                                                    (ds[["soft_lo", "soft_hi"]] * 100).round(1)], axis=1).to_string())
    bench = fig_rq1_benchmark()
    print("\n[fig2] (%):\n", exact_pct(bench, ["hard", "soft"]).unstack().to_string())
    grids = fig_rq2_grid()
    for j, g in grids.items():
        print(f"\n[fig3] {j}:\n", (g[[c for c, _, _ in CELLS] + ["excess_poor", "excess_lo", "excess_hi"]] * 100)
              .round(1).to_string())
    gaps = fig_rq3_gaps()
    for j, g in gaps.items():
        print(f"\n[fig4] {j}:\n", (g[["gap_hard", "gap_hard_lo", "gap_hard_hi"]] * 100).round(1).to_string())
    cm = fig_validation()
    print("\n[fig5]\n", cm.to_string(), "\nagree", int(np.trace(cm.to_numpy())), "of", int(cm.to_numpy().sum()))
