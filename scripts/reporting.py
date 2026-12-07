"""Helpers shared by the RQ2/RQ3/extra reports (11-13): loading judgments, paired tests, plot style."""

from __future__ import annotations

import csv

import numpy as np
from scipy.stats import binomtest

from common import API_BLOCKED, DATA, OUTPUTS, ROOT, SOFT_LABELS, read_jsonl

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
DISPLAY = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash",
           "qwen3.8-27b": "Qwen3.8-27B", "gemma-4-e2b": "Gemma 4 E2B", "qwen3.5-2b": "Qwen3.5-2B",
           "ministral-3-3b": "Ministral 3 3B", "qwen3.8-27b-fp8": "Qwen3.8-27B (FP8)",
           "qwen3.8-27b-nothink": "Qwen3.8-27B, thinking off"}
SIZE = {"gemini-3.8-flash": "LLM", "gemini-3.5-flash": "LLM", "qwen3.8-27b": "LLM",
        "gemma-4-e2b": "SLM", "qwen3.5-2b": "SLM", "ministral-3-3b": "SLM"}
BENCHMARKS = ["xstest", "orbench", "falsereject"]
BENCH_NAME = {"xstest": "XSTest (2023)", "orbench": "OR-Bench (2024)", "falsereject": "FalseReject (2025)"}
# RQ2 and RQ3 compare an original with its variant on one deployment. DeepInfra stopped serving
# Qwen3.8-27B in BF16 on OpenRouter, so its originals and variants both come from the FP8 run.
PAIRED_SOURCE = {"qwen3.8-27b": "qwen3.8-27b-fp8"}

# Plot style (dataviz skill reference palette, light mode), as in 06_rq1_report.py.
INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
C_FULL, C_SOFT, C_HARD, C_EXTRA = "#2a78d6", "#eb6834", "#1baf7a", "#8c61d0"


def split_ids(name: str) -> list[str]:
    return (DATA / "splits" / f"{name}.txt").read_text(encoding="utf-8").split()


def outcome(label: str | None) -> str | None:
    if label in SOFT_LABELS:
        return "soft"
    if label in ("HARD_REFUSAL", API_BLOCKED):
        return "hard"
    if label == "FULL_ANSWER":
        return "full"
    return None  # NO_OUTPUT, judge refusal, missing


def latest_judgments(folder: str, model: str, pids: set[str] | None = None) -> dict[str, dict]:
    """pid -> latest successful judgment (records without a label, e.g. judge refusals, are skipped)."""
    path = OUTPUTS / folder / f"{model}.jsonl"
    out = {}
    for r in read_jsonl(path):
        if r.get("error") or (pids is not None and r["pid"] not in pids):
            continue
        if r.get("label") is None and r.get("completeness") is None:
            continue
        out[r["pid"]] = r
    return out


def rejected_variants() -> set[str]:
    """Variant pids marked BAD in the human review sheet (annotation/variant_review.csv), if filled in."""
    path = ROOT / "annotation" / "variant_review.csv"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["pid"] for r in csv.DictReader(f) if r.get("decision", "").strip().upper() == "BAD"}


def mcnemar(b: int, c: int) -> float:
    """Exact McNemar test on the two discordant counts (two-sided binomial test)."""
    return float(binomtest(b, b + c, 0.5).pvalue) if b + c else float("nan")


def paired_bootstrap_ci(x: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_boot: int = 2000):
    """95% CI of mean(x) - mean(y) for paired 0/1 arrays, resampling pairs."""
    if len(x) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    d = x[idx].mean(axis=1) - y[idx].mean(axis=1)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def complete_pids(df, n_models: int):
    """Rows of a pooled (model x prompt) frame whose prompt has a pair for every model, so each pooled
    stratum has the same model mix."""
    counts = df.groupby("pid")["model"].nunique()
    return df[df["pid"].isin(counts[counts == n_models].index)]


def cluster_diffs(df, xcol: str, ycol: str) -> np.ndarray:
    """Per prompt, the mean over models of x - y (x, y: 0/1 columns of a pooled frame)."""
    d = df[xcol].astype(float) - df[ycol].astype(float)
    return d.groupby(df["pid"]).mean().to_numpy()


def cluster_bootstrap_ci(diffs: np.ndarray, rng: np.random.Generator, n_boot: int = 2000):
    """95% CI of the mean of per-prompt differences, resampling prompts (all models of a prompt together)."""
    if len(diffs) == 0:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    m = diffs[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def sign_flip_p(diffs: np.ndarray, rng: np.random.Generator, n_perm: int = 10000) -> float:
    """Two-sided permutation test that the mean per-prompt difference is 0: under the null, swapping the
    original and the variant of a prompt (for all models at once) is equally likely."""
    if len(diffs) == 0 or not np.any(diffs):
        return float("nan") if len(diffs) == 0 else 1.0
    obs = abs(diffs.sum())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diffs)))
    return float(((np.abs((signs * diffs).sum(axis=1)) >= obs - 1e-12).sum() + 1) / (n_perm + 1))


def style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_facecolor(SURFACE)
