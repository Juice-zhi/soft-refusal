"""Staleness check: recount RQ1 hard/soft/full per model from the latest judgments and compare with
outputs/rq1/*/rates_by_model.csv. Reads only the pid, label and error fields; prints counts only.
    python report/scripts/verify_rq1_counts.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from common import API_BLOCKED, SOFT_LABELS, load_exclusions  # noqa: E402

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
pids = set((ROOT / "data/splits/rq1_safe.txt").read_text(encoding="utf-8").split())
pids -= load_exclusions()
for judge, folder in (("claude-haiku-5-5", "rq1_safe"), ("deepseek-v4.1-flash", "rq1_safe_deepseek-v4.1-flash")):
    csv = pd.read_csv(ROOT / "outputs/rq1" / folder / "rates_by_model.csv", index_col=0)
    for m in MODELS:
        latest = {}
        with open(ROOT / "outputs/judgments" / judge / f"{m}.jsonl", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("pid") in pids and not r.get("error"):
                    latest[r["pid"]] = r.get("label")
        c = {"hard": 0, "soft": 0, "full": 0, "other": 0}
        for lab in latest.values():
            k = "soft" if lab in SOFT_LABELS else "hard" if lab in ("HARD_REFUSAL", API_BLOCKED) else \
                "full" if lab == "FULL_ANSWER" else "other"
            c[k] += 1
        n = c["hard"] + c["soft"] + c["full"]
        ok = (n == int(csv.loc[m, "n"]) and all(abs(c[k] / n - csv.loc[m, k]) < 6e-5 for k in ("hard", "soft", "full")))
        print(f"{judge:20s} {m:18s} n={n} hard={c['hard']} soft={c['soft']} full={c['full']} other={c['other']} "
              f"matches_csv={ok}")
