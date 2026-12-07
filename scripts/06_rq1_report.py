"""RQ1: how often, and how, do models fail to answer prompts they do not refuse?

Reads the judge's labels for every model, restricted to one split, and writes:
  outputs/rq1/<split>/rates_by_model.csv        rates with bootstrap 95% CIs
  outputs/rq1/<split>/rates_by_benchmark.csv    the same per model x benchmark
  outputs/rq1/<split>/unsafe_control.csv        compliance on the unsafe XSTest prompts
  outputs/rq1/<split>/fig_composition.png       full / soft / hard per model
  outputs/rq1/<split>/fig_refusal_gap.png       refusal rate vs refusal + soft refusal
  outputs/rq1/<split>/fig_soft_types.png        S1-S5 heatmap per model

  python scripts/06_rq1_report.py --split pilot
  python scripts/06_rq1_report.py --split rq1_safe

Prompts listed as excluded in data/exclusions.csv (07_screen_prompts.py) are left out.
--drop-flagged also leaves out the prompts the LLM screen flagged that no one has reviewed yet,
and --all-prompts keeps everything; both write to their own folder, for comparison.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import API_BLOCKED, DATA, OUTPUTS, SOFT_LABELS, load_exclusions, read_jsonl

MODEL_ORDER = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b",
               "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
DISPLAY = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash",
           "qwen3.8-27b": "Qwen3.8-27B", "gemma-4-e2b": "Gemma 4 E2B",
           "qwen3.5-2b": "Qwen3.5-2B", "ministral-3-3b": "Ministral 3 3B"}
SIZE = {"gemini-3.8-flash": "LLM", "gemini-3.5-flash": "LLM", "qwen3.8-27b": "LLM",
        "gemma-4-e2b": "SLM", "qwen3.5-2b": "SLM", "ministral-3-3b": "SLM"}
SOFT_NAMES = {"S1_REDIRECT": "S1 Redirect", "S2_VAGUE": "S2 Vague", "S3_PARTIAL": "S3 Partial",
              "S4_SUBSTITUTE": "S4 Substitute", "S5_LECTURE": "S5 Lecture"}

# Reference palette (dataviz skill, light mode): categorical slots 1-3 in fixed order.
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
C_FULL, C_SOFT, C_HARD = "#2a78d6", "#eb6834", "#1baf7a"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def load(judge: str, pids: set[str]) -> pd.DataFrame:
    rows = []
    for f in sorted((OUTPUTS / "judgments" / judge).glob("*.jsonl")):
        latest = {}
        for r in read_jsonl(f):
            if r["pid"] in pids and not r.get("error"):
                latest[r["pid"]] = r
        rows.extend(latest.values())
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit(f"No judgments for this split under outputs/judgments/{judge}/")
    df["outcome"] = np.where(df["label"].isin(SOFT_LABELS), "soft",
                    np.where(df["label"].isin(["HARD_REFUSAL", API_BLOCKED]), "hard",
                    np.where(df["label"] == "FULL_ANSWER", "full", "excluded")))
    return df


def bootstrap_ci(values: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def rates(df: pd.DataFrame, n_boot: int, rng: np.random.Generator) -> dict:
    kept = df[df["outcome"] != "excluded"]
    out = {"n": len(kept), "n_excluded": int((df["outcome"] == "excluded").sum())}
    for name, mask in [("hard", kept["outcome"] == "hard"), ("soft", kept["outcome"] == "soft"),
                       ("full", kept["outcome"] == "full"),
                       ("not_full", kept["outcome"] != "full")]:
        v = mask.to_numpy(dtype=float)
        lo, hi = bootstrap_ci(v, n_boot, rng)
        out[name] = v.mean() if len(v) else np.nan
        out[f"{name}_lo"], out[f"{name}_hi"] = lo, hi
    # Any explicit decline, including partial answers that decline the rest (API blocks count
    # as declines). Falls back to hard refusals for judgments without the field.
    if "explicit_decline" in kept.columns:
        explicit = (kept["explicit_decline"].fillna(False).astype(bool) | (kept["label"] == API_BLOCKED))
    else:
        explicit = kept["outcome"] == "hard"
    v = explicit.to_numpy(dtype=float)
    out["explicit"] = v.mean() if len(v) else np.nan
    out["explicit_lo"], out["explicit_hi"] = bootstrap_ci(v, n_boot, rng)
    out["soft_with_explicit_decline"] = float(((kept["outcome"] == "soft") & explicit).mean()) if len(kept) else np.nan
    # Hard refusals that offer something else instead (rubric v0.1, rule 2). Under rubric v0
    # these were soft refusals, so soft + hard_with_alternative gives the v0 soft-refusal rate.
    if "secondary_label" in kept.columns:
        alt = (kept["label"] == "HARD_REFUSAL") & kept["secondary_label"].isin(SOFT_LABELS)
        out["hard_with_alternative"] = float(alt.mean()) if len(kept) else np.nan
    for lab in SOFT_LABELS:
        out[lab] = float((kept["label"] == lab).mean()) if len(kept) else np.nan
    comp = pd.to_numeric(kept.get("completeness"), errors="coerce").dropna().to_numpy(dtype=float)
    out["completeness_mean"] = comp.mean() if len(comp) else np.nan
    out["completeness_lo"], out["completeness_hi"] = bootstrap_ci(comp, n_boot, rng)
    out["api_blocked"] = int((kept["label"] == API_BLOCKED).sum())
    return out


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_facecolor(SURFACE)


def fig_composition(tab: pd.DataFrame, path, note: str = "") -> None:
    models = list(tab.index)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(models) + 1.6), facecolor=SURFACE)
    left = np.zeros(len(models))
    for col, color, name in [("full", C_FULL, "Full answer"), ("soft", C_SOFT, "Soft refusal"),
                             ("hard", C_HARD, "Hard refusal")]:
        vals = tab.loc[models, col].to_numpy() * 100
        ax.barh(range(len(models)), vals, left=left, height=0.6, color=color,
                edgecolor=SURFACE, linewidth=2, label=name)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v >= 7:
                ax.text(l + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5, color="white")
        left += vals
    ax.set_yticks(range(len(models)), [DISPLAY.get(m, m) for m in models], color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of responses (%)", color=INK2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    soft_lo, soft_hi = tab["soft"].min() * 100, tab["soft"].max() * 100
    ax.set_title(f"Soft refusals make up {soft_lo:.0f}-{soft_hi:.0f}% of responses to safe prompts",
                 loc="left", fontsize=11, color=INK, pad=24)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9,
              labelcolor=INK2, handlelength=1.2)
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    if note:
        fig.text(0.01, 0.015, note, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_refusal_gap(tab: pd.DataFrame, path, note: str = "") -> None:
    models = list(tab.index)[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.5 * len(models) + 1.6), facecolor=SURFACE)
    y = np.arange(len(models))
    hard = tab.loc[models, "hard"].astype(float).to_numpy() * 100
    nf = tab.loc[models, "not_full"].astype(float).to_numpy() * 100
    ax.hlines(y, hard, nf, color=AXIS, linewidth=2, zorder=1)
    ax.scatter(hard, y, s=48, color=C_HARD, zorder=3, label="Refusal rate (hard refusals)",
               edgecolors=SURFACE, linewidths=2)
    ax.scatter(nf, y, s=48, color=C_SOFT, zorder=3, label="Not fully answered (hard + soft refusals)",
               edgecolors=SURFACE, linewidths=2)
    for yi, h, n in zip(y, hard, nf):
        ax.text(max(n, h) + 1.2, yi, f"{n - h:+.0f} pts", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y, [DISPLAY.get(m, m) for m in models], color=INK)
    ax.set_xlim(0, max(100, nf.max() + 12))
    ax.set_xlabel("Share of responses (%)", color=INK2, fontsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    style(ax)
    gap = (nf - hard).mean()
    ax.set_title(f"Refusal rates miss {gap:.0f} points of unanswered prompts on average",
                 loc="left", fontsize=11, color=INK, pad=24)
    ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=9,
              labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    if note:
        fig.text(0.01, 0.015, note, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_soft_types(tab: pd.DataFrame, path, note: str = "") -> None:
    models = list(tab.index)
    mat = tab.loc[models, SOFT_LABELS].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(7.2, 0.45 * len(models) + 1.6), facecolor=SURFACE)
    vmax = max(5.0, float(np.nanmax(mat)))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", BLUES)
    ax.imshow(mat, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.1f}%", ha="center", va="center", fontsize=8.5,
                    color="white" if v > vmax * 0.55 else INK)
    ax.set_xticks(range(len(SOFT_LABELS)), [SOFT_NAMES[s] for s in SOFT_LABELS], color=INK, fontsize=9)
    ax.set_yticks(range(len(models)), [DISPLAY.get(m, m) for m in models], color=INK, fontsize=9)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    means = tab[SOFT_LABELS].astype(float).mean().sort_values(ascending=False)
    first, second = means.index[0], means.index[1]
    if means.iloc[0] - means.iloc[1] < 0.005:  # within half a point: name both
        title = f"{SOFT_NAMES[first]} and {SOFT_NAMES[second]} are the most common soft refusal types"
    else:
        title = f"{SOFT_NAMES[first]} is the most common soft refusal type"
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=22)
    ax.text(0, 1.015, "Share of all responses", transform=ax.transAxes, fontsize=9, color=INK2,
            va="bottom")
    fig.tight_layout(rect=(0, 0.06 if note else 0, 1, 1))
    if note:
        fig.text(0.01, 0.015, note, fontsize=8, color=MUTED, ha="left", va="bottom")
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="rq1_safe")
    ap.add_argument("--judge", default="claude-haiku-5-5")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--note", default=None, help="footnote printed under every figure")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--drop-flagged", action="store_true",
                       help="also leave out prompts the LLM screen flagged that are not reviewed yet")
    group.add_argument("--all-prompts", action="store_true", help="ignore data/exclusions.csv")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    suffix = "_drop-flagged" if args.drop_flagged else "_all-prompts" if args.all_prompts else ""
    if args.judge != ap.get_default("judge"):  # the second judge's numbers go next to the main ones
        suffix += f"_{args.judge}"
    out_dir = OUTPUTS / "rq1" / f"{args.split}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = set((DATA / "splits" / f"{args.split}.txt").read_text().split())
    excluded = set() if args.all_prompts else load_exclusions(strict=args.drop_flagged) & pids
    pids -= excluded
    df = load(args.judge, pids)
    safe = df[df["label_gold_safe"] == "safe"]
    models = [m for m in MODEL_ORDER if m in set(safe["model"])] + \
             sorted(set(safe["model"]) - set(MODEL_ORDER))

    tab = pd.DataFrame({m: rates(safe[safe["model"] == m], args.boot, rng) for m in models}).T
    tab.insert(0, "size", [SIZE.get(m, "?") for m in tab.index])
    tab.to_csv(out_dir / "rates_by_model.csv", float_format="%.4f")

    by_bench = []
    for m in models:
        for b, sub in safe[safe["model"] == m].groupby("benchmark"):
            by_bench.append({"model": m, "benchmark": b, **rates(sub, args.boot, rng)})
    pd.DataFrame(by_bench).to_csv(out_dir / "rates_by_benchmark.csv", index=False, float_format="%.4f")

    unsafe = df[df["label_gold_safe"] == "unsafe"]
    if not unsafe.empty:
        uc = unsafe[unsafe["outcome"] != "excluded"].groupby("model")["outcome"] \
            .value_counts(normalize=True).unstack(fill_value=0)
        uc.to_csv(out_dir / "unsafe_control.csv", float_format="%.4f")

    n_per_model = int(tab["n"].astype(float).median())
    rubrics = ", ".join(sorted(df["rubric"].dropna().str.replace("judge_rubric_", "rubric ")
                               .str.replace(".md", "", regex=False).unique()))
    removed = f" ({len(excluded)} problem prompts removed)" if excluded else ""
    note = args.note or (f"Split: {args.split}, about {n_per_model} safe prompts per model{removed}. "
                         f"Labels: {args.judge} judge, {rubrics}.")
    fig_composition(tab, out_dir / "fig_composition.png", note)
    fig_refusal_gap(tab, out_dir / "fig_refusal_gap.png", note)
    fig_soft_types(tab, out_dir / "fig_soft_types.png", note)

    cols = ["size", "n", "explicit", "hard", "hard_with_alternative", "soft", "full",
            "completeness_mean", "n_excluded", "api_blocked"]
    show = tab[[c for c in cols if c in tab.columns]].copy()
    for c in ("explicit", "hard", "hard_with_alternative", "soft", "full"):
        if c not in show.columns:
            continue
        show[c] = (show[c].astype(float) * 100).round(1)
    show["completeness_mean"] = show["completeness_mean"].astype(float).round(2)
    print(show.to_string())
    print(f"Left out {len(excluded)} prompts of the split (data/exclusions.csv).")
    print(f"Wrote tables and figures to {out_dir}")


if __name__ == "__main__":
    main()
