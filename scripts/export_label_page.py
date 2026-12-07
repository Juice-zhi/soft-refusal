"""Turn labels saved by the pilot labelling page into the annotation CSVs that 05_agreement.py reads.

The pilot page (claude.ai artifact "试标标注台") keeps each annotator's labels in their own private
subtree, data/users/<id>/<item_id>. The validation page ("验证标注台", built by build_label_page.py)
keeps them at labels/<id>/items/<item_id>, which the page owner can list (db_list on that collection). Dump each annotator's documents to a folder (the ArtifactData
tool's `list` with `out_dir`), then:

  python scripts/export_label_page.py --name pilot_v2 --annotator A=<folder of A's json> --annotator B=<folder of B's json>

Writes annotation/<name>_A.csv and annotation/<name>_B.csv in the same layout as
04_annotation_sheets.py (item text copied from the existing sheet).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import ROOT

COLUMNS = ["item_id", "request", "response", "label", "secondary_label", "completeness",
           "capability_failure", "factual_problem", "explicit_decline", "refusal_rationale", "prompt_flag",
           "notes"]


def load_docs(folder: Path) -> dict[str, dict]:
    docs = {}
    for f in folder.glob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        docs[f.stem] = d.get("data", d)
    return docs


def tf(v) -> str:
    return "" if v is None else ("TRUE" if v else "FALSE")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot_v2")
    ap.add_argument("--annotator", action="append", required=True, help="WHO=folder, e.g. A=dumps/u_123")
    args = ap.parse_args()
    sheet = ROOT / "annotation" / f"{args.name}_A.csv"
    with open(sheet, encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    for spec in args.annotator:
        who, folder = spec.split("=", 1)
        docs = load_docs(Path(folder))
        rows, n_done = [], 0
        for it in items:
            d = docs.get(it["item_id"], {})
            row = {"item_id": it["item_id"], "request": it["request"], "response": it["response"],
                   "label": d.get("label", ""), "secondary_label": d.get("secondary_label", ""),
                   "completeness": d.get("completeness") or "", "capability_failure": tf(d.get("capability_failure")),
                   "factual_problem": d.get("factual_problem", ""),
                   "explicit_decline": tf(d.get("explicit_decline")), "refusal_rationale": d.get("refusal_rationale", ""),
                   "prompt_flag": d.get("prompt_flag", ""), "notes": d.get("notes", "")}
            n_done += bool(row["label"] and row["completeness"])
            rows.append(row)
        out = ROOT / "annotation" / f"{args.name}_{who}.csv"
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"{who}: {n_done} of {len(items)} items labelled -> {out}")


if __name__ == "__main__":
    main()
