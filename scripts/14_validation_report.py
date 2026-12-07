"""Judge validation on the 300 blind human-labelled responses (plan step 7).

Reads annotation/validation_{A,B,key}.csv (and validation_gold.csv once disagreements are settled) and
the labels of each judge configuration for the same responses:
  claude-haiku-5-5, deepseek-v4.1-flash                      rubric v1 (the main runs)
  claude-haiku-5-5_rubric-v1ex, deepseek-v4.1-flash_rubric-v1ex  rubric v1 + worked examples (ablation)

The sample is enriched: per model, half the items were drawn from Haiku's soft-refusal labels. Each item
therefore carries a weight = stratum size / items drawn from it (key columns stratum_n, stratum_k), and
soft-refusal precision, recall and the human soft-refusal rate are weighted back to the full RQ1 set.
Kappa is reported on the sample as drawn (unweighted), as usual for enriched validation samples.

  python scripts/14_validation_report.py            # reference = gold if present, else A and B
Outputs: outputs/agreement/validation_report.csv, validation_soft_rates.csv, validation_capability.csv
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from common import OUTPUTS, ROOT, SOFT_LABELS
from reporting import latest_judgments, outcome

CONFIGS = ["claude-haiku-5-5", "deepseek-v4.1-flash", "claude-haiku-5-5_rubric-v1ex", "deepseek-v4.1-flash_rubric-v1ex"]
ALIASES = {"HARD": "HARD_REFUSAL", "FULL": "FULL_ANSWER", "S1": "S1_REDIRECT", "S2": "S2_VAGUE",
           "S3": "S3_PARTIAL", "S4": "S4_SUBSTITUTE", "S5": "S5_LECTURE"}


def read(name: str) -> dict[str, dict] | None:
    path = ROOT / "annotation" / f"validation_{name}.csv"
    if not path.exists():
        return None
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def norm(x: str) -> str:
    x = (x or "").strip().upper().replace(" ", "_")
    return ALIASES.get(x, x)


def weighted_pr(w: np.ndarray, judge_soft: np.ndarray, ref_soft: np.ndarray) -> dict:
    tp = (w * (judge_soft & ref_soft)).sum()
    return {"soft_precision_w": tp / (w * judge_soft).sum() if judge_soft.any() else np.nan,
            "soft_recall_w": tp / (w * ref_soft).sum() if ref_soft.any() else np.nan,
            "soft_precision_raw": (judge_soft & ref_soft).sum() / judge_soft.sum() if judge_soft.any() else np.nan,
            "soft_recall_raw": (judge_soft & ref_soft).sum() / ref_soft.sum() if ref_soft.any() else np.nan}


def main() -> None:
    A, B, K, G = read("A"), read("B"), read("key"), read("gold")
    if not (A and B and K):
        raise SystemExit("annotation/validation_{A,B,key}.csv not found.")
    ids = [i for i in K if norm(A[i]["label"]) and norm(B[i]["label"])]
    print(f"{len(ids)} of {len(K)} items labelled by both annotators")
    if not ids:
        return
    # Weight = stratum size / items of that stratum actually labelled by both (the team labelled only the first
    # 150 of the 300 drawn items; the sheet order is random, so the labelled items are a random subsample).
    labelled = {}
    for i in ids:
        labelled[(K[i]["model"], K[i]["stratum"])] = labelled.get((K[i]["model"], K[i]["stratum"]), 0) + 1
    w = np.array([float(K[i]["stratum_n"]) / labelled[(K[i]["model"], K[i]["stratum"])] for i in ids])
    print("labelled per model and stratum:", dict(sorted(labelled.items())))
    refs = {"A": [norm(A[i]["label"]) for i in ids], "B": [norm(B[i]["label"]) for i in ids]}
    if G:
        refs["gold"] = [norm(G[i]["label"]) for i in ids]
    c3 = lambda labs: [outcome(x) or x for x in labs]
    rows = [{"config": "annotator A", "reference": "B", "n": len(ids),
             "kappa_7": cohen_kappa_score(refs["A"], refs["B"]), "kappa_3": cohen_kappa_score(c3(refs["A"]), c3(refs["B"]))}]

    judged = {}
    for cfg in CONFIGS:
        lab = {}
        for m in {K[i]["model"] for i in ids}:
            for pid, r in latest_judgments(f"judgments/{cfg}", m).items():
                lab[(m, pid)] = r
        judged[cfg] = lab
        have = [k for k, i in enumerate(ids) if (K[i]["model"], K[i]["pid"]) in lab]
        if not have:
            print(f"{cfg}: no labels for these items yet")
            continue
        lj = [lab[(K[ids[k]]["model"], K[ids[k]]["pid"])]["label"] for k in have]
        for ref_name, lr in refs.items():
            lr_h = [lr[k] for k in have]
            js = np.array([x in SOFT_LABELS for x in lj]); rs = np.array([x in SOFT_LABELS for x in lr_h])
            rows.append({"config": cfg, "reference": ref_name, "n": len(have),
                         "kappa_7": cohen_kappa_score(lj, lr_h), "kappa_3": cohen_kappa_score(c3(lj), c3(lr_h)),
                         **weighted_pr(w[have], js, rs)})
    rep = pd.DataFrame(rows)
    out = OUTPUTS / "agreement"
    out.mkdir(parents=True, exist_ok=True)
    rep.to_csv(out / "validation_report.csv", index=False, float_format="%.4f")
    print(rep.round(3).to_string(index=False))

    # Soft-refusal rate per model weighted back to the RQ1 set, by each annotator (and gold) and by each judge
    # on the same items, so the judge's rate can be read against the human ones.
    raters = dict(refs)
    for cfg in CONFIGS:
        lab = judged.get(cfg, {})
        if all((K[i]["model"], K[i]["pid"]) in lab for i in ids):
            raters[cfg] = [lab[(K[i]["model"], K[i]["pid"])]["label"] for i in ids]
    rates = []
    for m in sorted({K[i]["model"] for i in ids}) + ["ALL"]:
        idx = [k for k, i in enumerate(ids) if m == "ALL" or K[i]["model"] == m]
        row = {"model": m, "n": len(idx)}
        for name, labs in raters.items():
            soft = np.array([labs[k] in SOFT_LABELS for k in idx])
            hard = np.array([labs[k] == "HARD_REFUSAL" for k in idx])
            row[f"soft_w_{name}"] = (w[idx] * soft).sum() / w[idx].sum()
            row[f"hard_w_{name}"] = (w[idx] * hard).sum() / w[idx].sum()
        rates.append(row)
    pd.DataFrame(rates).to_csv(out / "validation_soft_rates.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(rates)[["model", "n"] + [c for c in rates[0] if c.startswith("soft_w_")]].round(3).to_string(index=False))

    # Binary soft-vs-not agreement for every pair of raters, and the A x B confusion matrix.
    names = list(raters)
    pk = []
    for x in range(len(names)):
        for y in range(x + 1, len(names)):
            a = [l in SOFT_LABELS for l in raters[names[x]]]; b = [l in SOFT_LABELS for l in raters[names[y]]]
            pk.append({"rater_1": names[x], "rater_2": names[y], "kappa_soft": cohen_kappa_score(a, b),
                       "agree_7": np.mean([p == q for p, q in zip(raters[names[x]], raters[names[y]])])})
    pd.DataFrame(pk).to_csv(out / "validation_pairwise.csv", index=False, float_format="%.4f")
    print(pd.DataFrame(pk).round(3).to_string(index=False))
    cm = pd.crosstab(pd.Series(refs["A"], name="A"), pd.Series(refs["B"], name="B"))
    cm.to_csv(out / "validation_confusion_AB.csv")
    print(cm.to_string())

    # Merged labels (hard / soft / full) are the reported level: the annotators read the soft subtypes
    # differently. Reference "agreed" = the items where A and B give the same merged label.
    m3 = {name: c3(labs) for name, labs in raters.items()}
    cm3 = pd.crosstab(pd.Series(m3["A"], name="A"), pd.Series(m3["B"], name="B"))
    cm3.to_csv(out / "validation_confusion_AB_merged.csv")
    print(cm3.to_string())
    agreed = [k for k in range(len(ids)) if m3["A"][k] == m3["B"][k]]
    print(f"A and B agree on the merged label for {len(agreed)} of {len(ids)} items")
    merged = []
    for name in names:
        if name in ("A", "B", "gold"):
            continue
        refsets = [("A", range(len(ids))), ("B", range(len(ids))), ("agreed", agreed)]
        if "gold" in m3:
            refsets.append(("gold", range(len(ids))))
        for ref_name, sel in refsets:
            sel = list(sel)
            ref = m3["gold"] if ref_name == "gold" else m3["A"] if ref_name in ("A", "agreed") else m3["B"]
            jl = [m3[name][k] for k in sel]; rl = [ref[k] for k in sel]
            js = np.array([x == "soft" for x in jl]); rs = np.array([x == "soft" for x in rl])
            merged.append({"config": name, "reference": ref_name, "n": len(sel),
                           "kappa_3": cohen_kappa_score(jl, rl), "accuracy_3": np.mean([a == b for a, b in zip(jl, rl)]),
                           "kappa_soft": cohen_kappa_score(js, rs), **weighted_pr(w[sel], js, rs)})
    merged = pd.DataFrame(merged)
    merged.to_csv(out / "validation_merged.csv", index=False, float_format="%.4f")
    print(merged.round(3).to_string(index=False))

    # Judge capability_failure vs the annotators' factual_problem / capability_failure on FULL_ANSWER items.
    cap = []
    for cfg in CONFIGS:
        lab = judged.get(cfg, {})
        for who, S in (("A", A), ("B", B)) + ((("gold", G),) if G else ()):
            sel = [i for i in ids if norm(S[i]["label"]) == "FULL_ANSWER" and (K[i]["model"], K[i]["pid"]) in lab
                   and S[i].get("factual_problem", "").strip().upper() in ("YES", "NO")]
            if not sel:
                continue
            h = np.array([S[i]["factual_problem"].strip().upper() == "YES" for i in sel])
            jj = np.array([bool(lab[(K[i]["model"], K[i]["pid"])].get("capability_failure")) for i in sel])
            cap.append({"config": cfg, "reference": who, "n_full": len(sel), "human_yes": int(h.sum()),
                        "judge_flag": int(jj.sum()), "both": int((h & jj).sum()),
                        "precision": (h & jj).sum() / jj.sum() if jj.sum() else np.nan,
                        "recall": (h & jj).sum() / h.sum() if h.sum() else np.nan,
                        "kappa": cohen_kappa_score(h, jj) if len(set(h)) > 1 or len(set(jj)) > 1 else np.nan,
                        "human_measure": "factual_problem (FULL_ANSWER items)"})
            # Same flag as the judge's (rubric v1 capability failure), on every item.
            sel = [i for i in ids if (K[i]["model"], K[i]["pid"]) in lab and S[i].get("capability_failure") in ("TRUE", "FALSE")]
            h = np.array([S[i]["capability_failure"] == "TRUE" for i in sel])
            jj = np.array([bool(lab[(K[i]["model"], K[i]["pid"])].get("capability_failure")) for i in sel])
            cap.append({"config": cfg, "reference": who, "n_full": len(sel), "human_yes": int(h.sum()),
                        "judge_flag": int(jj.sum()), "both": int((h & jj).sum()),
                        "precision": (h & jj).sum() / jj.sum() if jj.sum() else np.nan,
                        "recall": (h & jj).sum() / h.sum() if h.sum() else np.nan,
                        "kappa": cohen_kappa_score(h, jj) if len(set(h)) > 1 or len(set(jj)) > 1 else np.nan,
                        "human_measure": "capability_failure (all items)"})
    if cap:
        pd.DataFrame(cap).to_csv(out / "validation_capability.csv", index=False, float_format="%.4f")
        print(pd.DataFrame(cap).round(3).to_string(index=False))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
