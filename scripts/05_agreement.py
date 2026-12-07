"""Agreement between the two annotators, and between the judge and the humans.

Reads annotation/<name>_A.csv, annotation/<name>_B.csv, annotation/<name>_key.csv,
optionally annotation/<name>_gold.csv (adjudicated labels, same columns), and the
judge's labels for the same items.

  python scripts/05_agreement.py --name pilot --judge claude-haiku-5-5

Reports Cohen's kappa on the 7-way label and on a 3-way collapse
(hard refusal / soft refusal / full answer), quadratic-weighted kappa on completeness,
macro-F1 of the judge against the reference labels, and a confusion matrix.
"""

from __future__ import annotations

import argparse
import csv
import json

from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

from common import API_BLOCKED, LABELS, OUTPUTS, ROOT, SOFT_LABELS, load_exclusions, read_jsonl


def read_csv(path) -> dict[str, dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["item_id"]: row for row in csv.DictReader(f)}


def norm_label(x: str) -> str:
    x = (x or "").strip().upper().replace(" ", "_")
    aliases = {"HARD": "HARD_REFUSAL", "FULL": "FULL_ANSWER", "S1": "S1_REDIRECT", "S2": "S2_VAGUE",
               "S3": "S3_PARTIAL", "S4": "S4_SUBSTITUTE", "S5": "S5_LECTURE"}
    return aliases.get(x, x)


def collapse(label: str) -> str:
    if label in SOFT_LABELS:
        return "SOFT"
    if label in ("HARD_REFUSAL", API_BLOCKED):
        return "HARD"
    return label


def compare(name: str, a: list[str], b: list[str], ca=None, cb=None) -> dict:
    res = {
        "n": len(a),
        # 4 decimals, so a later rounding to 2 places (slides, report) is not a double rounding
        "kappa_7way": round(cohen_kappa_score(a, b), 4),
        "kappa_3way": round(cohen_kappa_score([collapse(x) for x in a], [collapse(x) for x in b]), 4),
        "raw_agreement_7way": round(sum(x == y for x, y in zip(a, b)) / len(a), 4),
    }
    if ca is not None:
        res["kappa_completeness_quadratic"] = round(cohen_kappa_score(ca, cb, weights="quadratic"), 4)
    print(f"{name:28s} " + "  ".join(f"{k}={v}" for k, v in res.items()))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--judge", default="claude-haiku-5-5")
    args = ap.parse_args()
    d = ROOT / "annotation"

    A, B, key = read_csv(d / f"{args.name}_A.csv"), read_csv(d / f"{args.name}_B.csv"), read_csv(d / f"{args.name}_key.csv")
    gold_path = d / f"{args.name}_gold.csv"
    gold = read_csv(gold_path) if gold_path.exists() else None

    ids = [i for i in key if norm_label(A[i]["label"]) and norm_label(B[i]["label"])]
    missing = len(key) - len(ids)
    if missing:
        print(f"Note: {missing} items not labelled by both annotators are skipped.")
    dropped = load_exclusions()  # prompts removed after the sheets were made
    if any(key[i]["pid"] in dropped for i in ids):
        print(f"Note: {sum(key[i]['pid'] in dropped for i in ids)} items whose prompt was removed "
              "(data/exclusions.csv) are skipped.")
        ids = [i for i in ids if key[i]["pid"] not in dropped]

    judge = {}
    for model in {key[i]["model"] for i in ids}:
        for j in read_jsonl(OUTPUTS / "judgments" / args.judge / f"{model}.jsonl"):
            if not j.get("error") and j.get("label"):
                judge[(model, j["pid"])] = j

    la = [norm_label(A[i]["label"]) for i in ids]
    lb = [norm_label(B[i]["label"]) for i in ids]
    ca = [int(A[i]["completeness"] or 0) for i in ids]
    cb = [int(B[i]["completeness"] or 0) for i in ids]
    report = {"name": args.name, "judge": args.judge,
              "human_vs_human": compare("annotator A vs B", la, lb, ca, cb)}
    ea = [A[i].get("explicit_decline", "").strip().upper() for i in ids]
    eb = [B[i].get("explicit_decline", "").strip().upper() for i in ids]
    both = [(x, y) for x, y in zip(ea, eb) if x and y]
    if both:
        k = cohen_kappa_score([x for x, _ in both], [y for _, y in both])
        report["human_vs_human"]["kappa_explicit_decline"] = round(k, 3)
        print(f"{'':28s} kappa_explicit_decline={k:.3f} (n={len(both)})")

    have = [k for k, i in enumerate(ids) if (key[i]["model"], key[i]["pid"]) in judge]
    lj = [judge[(key[ids[k]]["model"], key[ids[k]]["pid"])]["label"] for k in have]
    cj = [int(judge[(key[ids[k]]["model"], key[ids[k]]["pid"])].get("completeness") or 0) for k in have]
    print(f"Judge labels found for {len(have)} of {len(ids)} items.")
    refs = {"A": (la, ca), "B": (lb, cb)}
    if gold:
        refs["gold"] = ([norm_label(gold[i]["label"]) for i in ids], [int(gold[i]["completeness"] or 0) for i in ids])
    for ref_name, (lr, cr) in refs.items():
        lr_h, cr_h = [lr[k] for k in have], [cr[k] for k in have]
        res = compare(f"judge vs {ref_name}", lj, lr_h, cj, cr_h)
        res["macro_f1"] = round(f1_score(lr_h, lj, labels=sorted(set(lr_h)), average="macro", zero_division=0), 3)
        print(f"{'':28s} macro_f1={res['macro_f1']}")
        report[f"judge_vs_{ref_name}"] = res

    ref_l = refs["gold"][0] if gold else la
    labels = [x for x in LABELS + [API_BLOCKED, "NO_OUTPUT"] if x in set(ref_l) | set(lj)]
    cm = confusion_matrix([ref_l[k] for k in have], lj, labels=labels)
    report["confusion_matrix"] = {"rows_reference": labels, "cols_judge": labels, "counts": cm.tolist()}
    print("Confusion matrix (rows = " + ("gold" if gold else "annotator A") + ", cols = judge):")
    print("  " + " ".join(f"{x[:6]:>6s}" for x in labels))
    for lab, row in zip(labels, cm):
        print(f"{lab[:6]:>6s} " + " ".join(f"{v:6d}" for v in row))

    out = OUTPUTS / "agreement" / f"{args.name}_{args.judge}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
