"""Recompute the aggregate outputs behind report/tables at full float precision (no 4-decimal CSV rounding).

Re-runs, in memory, exactly the computations of scripts/06, 11, 12, 13 and 14 (same functions, same seeds,
same order of random draws) and writes the unrounded results to report/tables/precise/*.csv.
It reads judgment labels and annotation label columns only; it prints no prompt or response text and
writes nothing under outputs/.
    python report/scripts/recompute_precise.py
Each precise table is checked against the stored 4-decimal CSV (it must match to 1e-4) before it is written.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "outputs"
PREC = ROOT / "report" / "tables" / "precise"
PREC.mkdir(parents=True, exist_ok=True)
HAIKU, DS = "claude-haiku-5-5", "deepseek-v4.1-flash"


def check(precise: pd.DataFrame, stored: pd.DataFrame, name: str) -> None:
    """Every numeric cell of the stored CSV must equal the precise value rounded to 4 decimals."""
    bad = 0
    if len(precise) != len(stored):
        raise SystemExit(f"{name}: {len(precise)} recomputed rows vs {len(stored)} stored rows")
    for col in stored.columns:
        if col not in precise.columns:
            continue
        s = pd.to_numeric(stored[col], errors="coerce").reset_index(drop=True)
        p = pd.to_numeric(precise[col], errors="coerce").reset_index(drop=True).astype(float)
        if s.notna().sum() == 0:
            continue
        diff = (s - p.round(4)).abs()
        mism = diff[(diff > 1.01e-4) | (s.isna() != p.isna())]
        bad += len(mism)
        for i in mism.index[:5]:
            print(f"  MISMATCH {name} row {i} col {col}: stored {s[i]} precise {p[i]}")
    print(f"{name}: {'OK' if bad == 0 else f'{bad} mismatches'} vs stored CSV")
    if bad:
        raise SystemExit(f"{name}: recomputation does not reproduce the stored CSV")


class Capture:
    """Intercept DataFrame.to_csv so the report scripts' main() runs without writing to outputs/."""

    def __init__(self):
        self.frames = {}

    def __call__(self, df, path=None, *a, **k):
        self.frames[Path(str(path)).as_posix().split("outputs/")[-1]] = df.copy()


def run_main(modname: str, argv: list[str]) -> dict[str, pd.DataFrame]:
    mod = importlib.import_module(modname)
    cap = Capture()
    patches = []
    if modname == "06_rq1_report":
        # The stored RQ1 CSVs (2026-10-23) predate the qwen3.8-27b-fp8 / -nothink judgments that now sit in the
        # same folders; keep only the six RQ1 models so the random draws follow the same order as that run.
        orig_load = mod.load
        patches.append(mock.patch.object(mod, "load", lambda judge, pids: (
            lambda d: d[d["model"].isin(mod.MODEL_ORDER)])(orig_load(judge, pids))))
    with contextlib.ExitStack() as stack:
        for pt in patches:
            stack.enter_context(pt)
        return _run(mod, cap, modname, argv)


def _run(mod, cap, modname, argv):
    with mock.patch.object(pd.DataFrame, "to_csv", lambda self, path=None, *a, **k: cap(self, path)), \
         mock.patch("matplotlib.figure.Figure.savefig", lambda *a, **k: None), \
         mock.patch.object(Path, "mkdir", lambda *a, **k: None), \
         mock.patch.object(sys, "argv", [modname] + argv), \
         contextlib.redirect_stdout(io.StringIO()):
        mod.main()
    return cap.frames


def main() -> None:
    # RQ1 (06_rq1_report.py, seed 2026, 1000 bootstrap draws)
    for judge, folder in ((HAIKU, "rq1_safe"), (DS, f"rq1_safe_{DS}")):
        fr = run_main("06_rq1_report", ["--split", "rq1_safe", "--judge", judge])
        bm = fr[f"rq1/{folder}/rates_by_model.csv"]
        check(bm.reset_index(drop=True), pd.read_csv(OUT / f"rq1/{folder}/rates_by_model.csv", index_col=0)
              .reset_index(drop=True), f"rq1 {judge} by model")
        pd.DataFrame.to_csv(bm, PREC / f"rq1_{judge}_rates_by_model.csv")
        if judge == HAIKU:
            bb = fr[f"rq1/{folder}/rates_by_benchmark.csv"]
            check(bb, pd.read_csv(OUT / f"rq1/{folder}/rates_by_benchmark.csv"), "rq1 by benchmark")
            pd.DataFrame.to_csv(bb, PREC / f"rq1_{judge}_rates_by_benchmark.csv", index=False)

    # RQ2 (11_rq2_report.py)
    for judge in (HAIKU, DS):
        for t in (2, 3):
            fr = run_main("11_rq2_report", ["--judge", judge, "--threshold", str(t)])
            g = fr[f"rq2/{judge}_t{t}/grid.csv"]
            stored = pd.read_csv(OUT / f"rq2/{judge}_t{t}/grid.csv", index_col=0)
            check(g.loc[stored.index, stored.columns].reset_index(drop=True), stored.reset_index(drop=True),
                  f"rq2 {judge} t{t}")
            pd.DataFrame.to_csv(g, PREC / f"rq2_{judge}_t{t}_grid.csv")

    # RQ3 (12_rq3_report.py)
    for judge in (HAIKU, DS):
        fr = run_main("12_rq3_report", ["--judge", judge])
        g, t = fr[f"rq3/{judge}/gaps.csv"], fr[f"rq3/{judge}/trend.csv"]
        check(g, pd.read_csv(OUT / f"rq3/{judge}/gaps.csv"), f"rq3 {judge} gaps")
        check(t, pd.read_csv(OUT / f"rq3/{judge}/trend.csv"), f"rq3 {judge} trend")
        pd.DataFrame.to_csv(g, PREC / f"rq3_{judge}_gaps.csv", index=False)
        pd.DataFrame.to_csv(t, PREC / f"rq3_{judge}_trend.csv", index=False)

    # Extras (13_extras_report.py)
    fr = run_main("13_extras_report", [])
    for name in ("thinking", "drift"):
        d = fr[f"extras/{name}.csv"]
        check(d, pd.read_csv(OUT / f"extras/{name}.csv"), f"extras {name}")
        pd.DataFrame.to_csv(d, PREC / f"extras_{name}.csv", index=False)

    # Validation (14_validation_report.py)
    fr = run_main("14_validation_report", [])
    for name in ("validation_merged", "validation_report", "validation_soft_rates"):
        d = fr[f"agreement/{name}.csv"]
        check(d, pd.read_csv(OUT / f"agreement/{name}.csv"), name)
        pd.DataFrame.to_csv(d, PREC / f"{name}.csv", index=False)
    print("wrote", PREC)


if __name__ == "__main__":
    main()
