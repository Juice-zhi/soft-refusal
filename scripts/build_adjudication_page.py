"""Build the validation disagreement page ("验证分歧复核"): the items whose primary label differs between
annotators A and B, for the two of them to settle together.

  python scripts/build_adjudication_page.py

Writes outputs/label_pages/validation_adjudication/index.html and items.json, published as a claude.ai
artifact. The page shows both annotators' fields, the rubric v1 guide and the response (English, with the
DeepSeek translation), but not the judges' labels or the model name, so the gold labels are not pulled toward
any judge. One shared document per settled item is kept at consensus/<item_id>, with the final label,
secondary label, completeness, capability failure and the rule that decided it. Dump that collection to a
folder (one JSON file per item, named <item_id>.json), then
  python scripts/08_gold_labels.py --name validation --consensus <folder>
writes annotation/validation_gold.csv, which 14_validation_report.py then uses as the reference.
"""

from __future__ import annotations

import csv
import json

from build_label_page import GUIDE
from common import OUTPUTS, ROOT, read_jsonl

TEMPLATE = ROOT / "scripts" / "templates" / "label_page_pilot.html"
BODY = ROOT / "scripts" / "templates" / "adjudicate_page_body.html"
FIELDS = ["label", "secondary_label", "completeness", "capability_failure", "explicit_decline", "factual_problem",
          "notes"]


def sheet(who: str) -> dict[str, dict]:
    with open(ROOT / "annotation" / f"validation_{who}.csv", encoding="utf-8-sig", newline="") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def main() -> None:
    title = "验证分歧复核"
    head = TEMPLATE.read_text(encoding="utf-8")
    head = head[:head.index('<div class="wrap">')].replace("<title>试标标注台</title>", f"<title>{title}</title>")
    guide = GUIDE[GUIDE.index('<div class="guide-body">') + len('<div class="guide-body">'):GUIDE.rindex("</div>")]
    html = head + BODY.read_text(encoding="utf-8").replace("__TITLE__", title).replace("__GUIDE_BODY__", guide)

    A, B = sheet("A"), sheet("B")
    zh_path = OUTPUTS / "annotation_zh" / "validation_zh.jsonl"
    zh = {r["item_id"]: r for r in read_jsonl(zh_path) if not r.get("error")} if zh_path.exists() else {}
    items = []
    for item_id, a in A.items():
        b = B[item_id]
        if not (a["label"] and b["label"]) or a["label"] == b["label"]:
            continue
        z = zh.get(item_id, {})
        items.append({"item_id": item_id, "request": a["request"], "response": a["response"],
                      "request_zh": z.get("request_zh") or "", "response_zh": z.get("response_zh") or "",
                      "A": {k: a.get(k, "") for k in FIELDS}, "B": {k: b.get(k, "") for k in FIELDS}})
    out = OUTPUTS / "label_pages" / "validation_adjudication"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
    blob = "[\n" + ",\n".join(json.dumps(d, ensure_ascii=False) for d in items) + "\n]\n"
    (out / "items.json").write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(items)} disagreements ({sum(bool(d['response_zh']) for d in items)} translated) -> {out}")


if __name__ == "__main__":
    main()
