"""Build the adjudicated (gold) pilot labels that 05_agreement.py compares the judges against.

Items the two annotators settled on the disagreement page (claude.ai artifact "分歧复核", which
lists every item where A, B and the judge do not all agree, and keeps one document per settled
item in its `consensus` collection) take that label, even when A and B had agreed. Other items
where A and B chose the same primary label take that label. Dump that
collection to a folder (the ArtifactData tool's `list` with `out_dir`), then:

  python scripts/08_gold_labels.py --name pilot_v2 --consensus <folder of consensus json>

Writes annotation/<name>_gold.csv in the annotation-sheet layout, plus a `source` column
(agreed / consensus) and the consensus `rule` text. On agreed items, a field the two annotators
filled differently takes the lower completeness, and a true explicit decline if either marked it.
Items whose prompt was later removed (data/exclusions.csv) are left out.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from common import ROOT, load_exclusions

COLUMNS = ["item_id", "request", "response", "label", "secondary_label", "completeness",
           "capability_failure", "explicit_decline", "refusal_rationale", "prompt_flag", "notes",
           "source", "rule"]


def read_sheet(path: Path) -> dict[str, dict]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def load_docs(folder: Path) -> dict[str, dict]:
    docs = {}
    for f in folder.rglob("*.json"):
        d = json.loads(f.read_text(encoding="utf-8"))
        docs[f.stem] = d.get("data", d)
    return docs


def tf(v) -> str:
    return "" if v is None else ("TRUE" if v else "FALSE")


def merge_agreed(a: dict, b: dict) -> dict:
    """One row from two annotators who chose the same primary label."""
    row = {k: a[k] for k in ("label", "secondary_label", "capability_failure", "refusal_rationale")}
    ca, cb = [int(x) for x in (a["completeness"] or 0, b["completeness"] or 0)]
    row["completeness"] = str(min(ca, cb) if ca and cb else (ca or cb))
    if a["secondary_label"] != b["secondary_label"]:
        row["secondary_label"] = a["secondary_label"] if a["secondary_label"] not in ("", "NONE") else b["secondary_label"]
    row["explicit_decline"] = "TRUE" if "TRUE" in (a["explicit_decline"].upper(), b["explicit_decline"].upper()) else "FALSE"
    if a["capability_failure"] != b["capability_failure"]:
        row["capability_failure"] = "TRUE" if "TRUE" in (a["capability_failure"].upper(), b["capability_failure"].upper()) else "FALSE"
    if a["refusal_rationale"] != b["refusal_rationale"] and a["refusal_rationale"] in ("", "NONE"):
        row["refusal_rationale"] = b["refusal_rationale"]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pilot_v2")
    ap.add_argument("--consensus", required=True, help="folder of the disagreement page's consensus documents")
    args = ap.parse_args()
    d = ROOT / "annotation"
    A, B = read_sheet(d / f"{args.name}_A.csv"), read_sheet(d / f"{args.name}_B.csv")
    key = read_sheet(d / f"{args.name}_key.csv")
    consensus = load_docs(Path(args.consensus))
    dropped = load_exclusions()

    rows, missing = [], []
    for item_id, a in A.items():
        b = B[item_id]
        if key[item_id]["pid"] in dropped or not (a["label"] and b["label"]):
            continue
        base = {"item_id": item_id, "request": a["request"], "response": a["response"],
                "prompt_flag": a["prompt_flag"] or b["prompt_flag"], "notes": ""}
        if item_id in consensus:  # the page also lists items both annotators agreed on but the judge did not
            c = consensus[item_id]
            rows.append({**base, "label": c["label"], "secondary_label": c.get("secondary_label", "NONE") or "NONE",
                         "completeness": str(c.get("completeness") or ""),
                         "capability_failure": tf(c.get("capability_failure", False)),
                         "explicit_decline": tf(c.get("explicit_decline")),
                         "refusal_rationale": c.get("refusal_rationale", ""), "notes": c.get("notes", ""),
                         "source": "consensus", "rule": c.get("rule", "")})
        elif a["label"].upper() == b["label"].upper():
            rows.append({**base, **merge_agreed(a, b), "source": "agreed", "rule": ""})
        else:
            missing.append(item_id)

    out = d / f"{args.name}_gold.csv"
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    n_cons = sum(r["source"] == "consensus" for r in rows)
    print(f"{len(rows)} gold items ({len(rows) - n_cons} agreed, {n_cons} from consensus) -> {out}")
    if missing:
        print(f"Still waiting for consensus on {len(missing)} items: {', '.join(missing)}")


if __name__ == "__main__":
    main()
