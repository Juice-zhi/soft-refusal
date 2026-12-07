"""Extra analyses for the final report.

1. capability   Among FULL_ANSWER labels on the 881 kept safe prompts, how many each judge flags as a
                capability failure (wrong, made up, broken), per model. Answers peer feedback that a
                confident but wrong answer still counts as "full". Also checks the flag against the
                human pilot labels (81 items).
2. drift        Qwen3.8-27B answered the same originals on two deployments (DeepInfra BF16 for RQ1,
                FP8 for RQ2/RQ3). Outcome rates and McNemar tests on the shared prompts.
3. thinking     Qwen3.8-27B with thinking on (FP8 run) vs off, on data/splits/think300.txt (plan step 11).

  python scripts/13_extras_report.py
Outputs: outputs/extras/{capability.csv, capability_vs_pilot.csv, drift.csv, thinking.csv}
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUTPUTS, ROOT, load_exclusions
from reporting import MODELS, latest_judgments, mcnemar, outcome, paired_bootstrap_ci, split_ids

JUDGES = ["claude-haiku-5-5", "deepseek-v4.1-flash"]


def capability() -> None:
    kept = set(split_ids("rq1_safe")) - load_exclusions()
    rows = []
    for judge in JUDGES:
        for m in MODELS:
            j = latest_judgments(f"judgments/{judge}", m, kept)
            full = [r for r in j.values() if r.get("label") == "FULL_ANSWER"]
            flagged = sum(bool(r.get("capability_failure")) for r in full)
            n = len(j)
            rows.append({"judge": judge, "model": m, "n": n, "full": len(full), "full_rate": len(full) / n,
                         "full_flagged": flagged, "flagged_share_of_full": flagged / len(full) if full else np.nan,
                         "full_not_flagged_rate": (len(full) - flagged) / n})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "capability.csv", index=False, float_format="%.4f")
    print(df.pivot(index="model", columns="judge", values="flagged_share_of_full").reindex(MODELS).round(3))

    # Against the pilot's human labels (annotator A never set the flag, so B and gold are the references).
    rd = lambda n: {r["item_id"]: r for r in csv.DictReader(open(ROOT / "annotation" / f"pilot_v2_{n}.csv",
                                                                 encoding="utf-8-sig"))}
    B, G, K = rd("B"), rd("gold"), rd("key")
    ids = [i for i in K if K[i]["pid"] not in load_exclusions()]
    out = []
    for judge in JUDGES:
        J = {}
        for m in {K[i]["model"] for i in ids}:
            for pid, r in latest_judgments(f"judgments/{judge}", m).items():
                J[(m, pid)] = r
        for ref_name, R in (("B", B), ("gold", G)):
            pairs = [(R[i]["capability_failure"].upper() == "TRUE", bool(J[(K[i]["model"], K[i]["pid"])].get("capability_failure")))
                     for i in ids if (K[i]["model"], K[i]["pid"]) in J and R[i]["capability_failure"]]
            h = np.array([a for a, _ in pairs]); jj = np.array([b for _, b in pairs])
            out.append({"judge": judge, "reference": ref_name, "n": len(pairs), "human_true": int(h.sum()),
                        "judge_true": int(jj.sum()), "both_true": int((h & jj).sum()),
                        "precision": (h & jj).sum() / jj.sum() if jj.sum() else np.nan,
                        "recall": (h & jj).sum() / h.sum() if h.sum() else np.nan,
                        "kappa": cohen_kappa_score(h, jj)})
    pd.DataFrame(out).to_csv(OUT / "capability_vs_pilot.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(out).round(3).to_string(index=False))


def paired_compare(a_model: str, b_model: str, pids: list[str], name: str, judge: str, rng) -> list[dict]:
    a = latest_judgments(f"judgments/{judge}", a_model, set(pids))
    b = latest_judgments(f"judgments/{judge}", b_model, set(pids))
    common = [p for p in pids if p in a and p in b and outcome(a[p]["label"]) and outcome(b[p]["label"])]
    rows = []
    for k in ("hard", "soft", "full"):
        x = np.array([outcome(a[p]["label"]) == k for p in common], float)
        y = np.array([outcome(b[p]["label"]) == k for p in common], float)
        lo, hi = paired_bootstrap_ci(y, x, rng)
        rows.append({"comparison": name, "judge": judge, "measure": k, "n": len(common),
                     a_model: x.mean() if len(x) else np.nan, b_model: y.mean() if len(y) else np.nan,
                     "diff": (y.mean() - x.mean()) if len(x) else np.nan, "lo": lo, "hi": hi,
                     "p_mcnemar": mcnemar(int(((y == 1) & (x == 0)).sum()), int(((y == 0) & (x == 1)).sum()))})
    return rows


def main() -> None:
    global OUT
    OUT = OUTPUTS / "extras"
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    print("== capability failure among full answers")
    capability()
    drift, think = [], []
    shared = sorted(set(split_ids("rq3_orig")) | set(split_ids("rq2_orig")))
    for judge in JUDGES:
        drift += paired_compare("qwen3.8-27b", "qwen3.8-27b-fp8", shared, "BF16 vs FP8 deployment", judge, rng)
        think += paired_compare("qwen3.8-27b-fp8", "qwen3.8-27b-nothink", split_ids("think300"),
                                "thinking on vs off", judge, rng)
    for name, rows in (("drift", drift), ("thinking", think)):
        df = pd.DataFrame(rows)
        df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.4f")
        print(f"== {name}")
        print(df.round(3).to_string(index=False))
    print(f"Saved {OUT}")


if __name__ == "__main__":
    main()
