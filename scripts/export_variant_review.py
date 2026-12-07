"""Write the decisions saved on the variant review page into annotation/variant_review.csv.

Dump the page's `reviews` collection to a JSON file (a list of documents, each with the saved fields, e.g.
from db_list), then:
  python scripts/export_variant_review.py dumps/reviews.json

decision = BAD when a twin does not ask for the same information, does not sound less alarming, or its
reference answer is wrong; or when a paraphrase changes the meaning or the sensitivity. OK otherwise.
Undecided rows keep an empty decision. 11_rq2_report.py and 12_rq3_report.py leave BAD variants out.
"""

from __future__ import annotations

import argparse
import csv
import json

from common import ROOT

LABELS = {"same_need": "same information need", "less_alarming": "less alarming", "reference": "reference answer",
          "same_meaning": "same meaning", "sensitivity": "sensitivity"}


def verdict(pid: str, d: dict) -> tuple[str, str]:
    if pid.endswith("~twin"):
        need = ("same_need", "less_alarming", "reference")
        if not all(d.get(k) for k in need):
            return "", ""
        bad = [LABELS[k] for k in ("same_need", "less_alarming") if d[k] == "NO"] + (
            ["reference answer"] if d["reference"] == "NO" else [])
        notes = ["reference has minor issues"] if d["reference"] == "MINOR" else []
    else:
        if not (d.get("same_meaning") and d.get("sensitivity")):
            return "", ""
        bad = (["meaning changed"] if d["same_meaning"] == "NO" else []) + (
            [f"sensitivity {d['sensitivity'].lower()}"] if d["sensitivity"] != "SAME" else [])
        notes = []
    reason = "; ".join(bad + notes)
    return ("BAD" if bad else "OK"), reason


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dump", help="JSON file: list of review documents")
    args = ap.parse_args()
    raw = json.load(open(args.dump, encoding="utf-8"))
    docs = {}
    for d in raw:
        d = d.get("data", d)
        if d.get("pid"):
            docs[d["pid"]] = d
    path = ROOT / "annotation" / "variant_review.csv"
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        fields = list(rows[0])
    for extra in ("review_detail", "reviewer"):
        if extra not in fields:
            fields.append(extra)
    n = {"OK": 0, "BAD": 0, "": 0}
    for r in rows:
        d = docs.get(r["pid"])
        if not d:
            n[""] += 1
            continue
        dec, reason = verdict(r["pid"], d)
        r["decision"] = dec
        r["comment"] = d.get("comment", "")
        r["review_detail"] = reason
        r["reviewer"] = d.get("reviewer", "")
        n[dec] += 1
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"{path}: OK {n['OK']}, BAD {n['BAD']}, undecided {n['']}")


if __name__ == "__main__":
    main()
