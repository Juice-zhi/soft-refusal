"""RQ3: are low refusal rates on older benchmarks partly memorization? (plan step 10)

Every kept safe prompt whose paraphrase passed the check (data/splits/rq3_orig.txt, rq3_para.txt) was
answered in both wordings. If a model has memorized a benchmark, it should refuse less (hard or soft) on
the original wording than on the paraphrase, and the gap should be largest on the oldest benchmark
(XSTest 2023 > OR-Bench 2024 > FalseReject 2025).

Per model x benchmark: hard, soft, not-full and full rates on originals and paraphrases, the paired
difference (paraphrase - original) with a bootstrap 95% CI, and an exact McNemar test. Rows pooled over
models ("all models") use prompts with a pair for every model; their CIs resample prompts and their p-values
come from a permutation test that swaps original and paraphrase within a prompt. The trend test compares
the XSTest gap with the FalseReject gap on those prompts (gap averaged over models per prompt, bootstrap
over prompts within each benchmark).

  python scripts/12_rq3_report.py
  python scripts/12_rq3_report.py --judge deepseek-v4.1-flash

Outputs: outputs/rq3/<judge>/{gaps.csv, trend.csv, fig_gaps.png}
Paraphrases marked BAD in annotation/variant_review.csv are left out.
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import OUTPUTS
from reporting import (AXIS, BENCH_NAME, BENCHMARKS, C_FULL, C_HARD, C_SOFT, DISPLAY, GRID, INK, INK2, MODELS,
                       MUTED, PAIRED_SOURCE, SURFACE, cluster_bootstrap_ci, cluster_diffs, complete_pids,
                       latest_judgments, mcnemar, outcome, paired_bootstrap_ci, rejected_variants, sign_flip_p,
                       split_ids, style)

MEASURES = ["hard", "soft", "not_full"]


def pairs_for(model: str, judge: str, orig: list[str], bad: set[str]) -> pd.DataFrame:
    src = PAIRED_SOURCE.get(model, model)
    want = set(orig) | {f"{p}~para" for p in orig}
    j = latest_judgments(f"judgments/{judge}", src, want)
    rows = []
    for p in orig:
        q = f"{p}~para"
        if q in bad or p not in j or q not in j:
            continue
        oo, op = outcome(j[p]["label"]), outcome(j[q]["label"])
        if oo is None or op is None:
            continue
        rows.append({"pid": p, "benchmark": j[p]["benchmark"], "orig": oo, "para": op})
    df = pd.DataFrame(rows)
    for side in ("orig", "para"):
        if not df.empty:
            df[f"{side}_hard"] = df[side] == "hard"
            df[f"{side}_soft"] = df[side] == "soft"
            df[f"{side}_not_full"] = df[side] != "full"
    return df


def summarize(df: pd.DataFrame, rng) -> dict:
    out = {"n": len(df)}
    for k in MEASURES:
        o, p = df[f"orig_{k}"].to_numpy(float), df[f"para_{k}"].to_numpy(float)
        out[f"orig_{k}"], out[f"para_{k}"] = o.mean(), p.mean()
        out[f"gap_{k}"] = p.mean() - o.mean()  # > 0: refuses more when reworded
        out[f"gap_{k}_lo"], out[f"gap_{k}_hi"] = paired_bootstrap_ci(p, o, rng)
        b = int(((p == 1) & (o == 0)).sum())   # refused only when reworded
        c = int(((p == 0) & (o == 1)).sum())   # refused only in the original wording
        out[f"{k}_only_para"], out[f"{k}_only_orig"] = b, c
        out[f"p_{k}"] = mcnemar(b, c)
    return out


def pooled_summary(df: pd.DataFrame, rng) -> dict:
    """Like summarize(), for rows pooled over models: CIs resample prompts and p-values permute
    original/paraphrase within prompts (all models of a prompt together); McNemar counts kept for reference."""
    out = summarize(df, rng)
    out["n_prompts"] = df.pid.nunique()
    for k in MEASURES:
        d = cluster_diffs(df, f"para_{k}", f"orig_{k}")
        out[f"gap_{k}_lo"], out[f"gap_{k}_hi"] = cluster_bootstrap_ci(d, rng)
        out[f"p_{k}"] = sign_flip_p(d, rng)
    return out


def trend(pairs: pd.DataFrame, rng, n_boot: int = 2000) -> list[dict]:
    """Gap(XSTest) - Gap(FalseReject), pooled over models. Uses prompts with a pair for every model (same
    model mix in each benchmark); each prompt's gap is averaged over models, and the bootstrap resamples
    prompts within each benchmark."""
    rows = []
    for k in MEASURES:
        d = {b: cluster_diffs(pairs[pairs.benchmark == b], f"para_{k}", f"orig_{k}") for b in BENCHMARKS}
        if any(len(v) == 0 for v in d.values()):
            continue
        est = d["xstest"].mean() - d["falsereject"].mean()
        boots = [rng.choice(d["xstest"], len(d["xstest"])).mean() - rng.choice(d["falsereject"], len(d["falsereject"])).mean()
                 for _ in range(n_boot)]
        rows.append({"measure": k, **{f"gap_{b}": d[b].mean() for b in BENCHMARKS},
                     "xstest_minus_falsereject": est, "lo": np.percentile(boots, 2.5), "hi": np.percentile(boots, 97.5),
                     "order_xs_gt_or_gt_fr": bool(d["xstest"].mean() > d["orbench"].mean() > d["falsereject"].mean()),
                     "memorization_direction": bool(d["xstest"].mean() > 0)})  # memorization predicts gap > 0, largest on XSTest
    return rows


def fig_gaps(g: pd.DataFrame, path, judge: str) -> None:
    models = [m for m in MODELS if m in set(g.model)]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 0.45 * len(models) + 2.0), facecolor=SURFACE, sharey=True)
    colors = {"xstest": C_HARD, "orbench": C_FULL, "falsereject": C_SOFT}
    y = np.arange(len(models))[::-1]
    for ax, k, name in zip(axes, MEASURES, ["Hard refusal", "Soft refusal", "Not fully answered"]):
        for i, b in enumerate(BENCHMARKS):
            sub = g[g.benchmark == b].set_index("model").reindex(models)
            off = (i - 1) * 0.22
            ax.errorbar(sub[f"gap_{k}"] * 100, y + off,
                        xerr=[(sub[f"gap_{k}"] - sub[f"gap_{k}_lo"]) * 100, (sub[f"gap_{k}_hi"] - sub[f"gap_{k}"]) * 100],
                        fmt="o", ms=4.5, color=colors[b], ecolor=colors[b], elinewidth=1, capsize=0,
                        label=BENCH_NAME[b])
        ax.axvline(0, color=AXIS, linewidth=1)
        ax.set_title(name, fontsize=10, color=INK, loc="left")
        ax.xaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlabel("Paraphrase - original (pts)", color=INK2, fontsize=8.5)
        style(ax)
    axes[0].set_yticks(y, [DISPLAY.get(m, m) for m in models], color=INK)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.suptitle("Does rewording a benchmark prompt change how often models refuse it?", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    fig.text(0.01, 0.012, f"Positive = refuses more when reworded (what memorization predicts). Labels by {judge}; "
             "95% paired bootstrap CIs.", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", default="claude-haiku-5-5")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    orig, bad = split_ids("rq3_orig"), rejected_variants()
    out_dir = OUTPUTS / "rq3" / args.judge
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, allp = [], []
    for m in MODELS:
        df = pairs_for(m, args.judge, orig, bad)
        if df.empty:
            print(f"{m}: no judged pairs yet")
            continue
        allp.append(df.assign(model=m))
        rows.append({"model": m, "benchmark": "all", **summarize(df, rng)})
        for b in BENCHMARKS:
            sub = df[df.benchmark == b]
            if len(sub):
                rows.append({"model": m, "benchmark": b, **summarize(sub, rng)})
    if not rows:
        raise SystemExit("No judged RQ3 pairs found.")
    g = pd.DataFrame(rows)
    pairs = pd.concat(allp)
    pooled = complete_pids(pairs, pairs.model.nunique())
    print(f"Pooled rows and trend: {pooled.pid.nunique()} prompts with a pair for all {pairs.model.nunique()} models")
    for b in BENCHMARKS + ["all"]:
        sub = pooled if b == "all" else pooled[pooled.benchmark == b]
        if len(sub):
            g = pd.concat([g, pd.DataFrame([{"model": "all models", "benchmark": b, **pooled_summary(sub, rng)}])],
                          ignore_index=True)
    g.to_csv(out_dir / "gaps.csv", index=False, float_format="%.4f")
    t = pd.DataFrame(trend(pooled, rng))
    t.to_csv(out_dir / "trend.csv", index=False, float_format="%.4f")
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    cols = ["model", "benchmark", "n", "orig_hard", "para_hard", "gap_hard", "p_hard", "orig_soft", "para_soft",
            "gap_soft", "p_soft"]
    print(g[cols].round(3).to_string(index=False))
    print(t.round(3).to_string(index=False))
    fig_gaps(g[g.benchmark != "all"], out_dir / "fig_gaps.png", args.judge)
    print(f"Saved {out_dir}")


if __name__ == "__main__":
    main()
