"""Build the variant review page (human check of the RQ2 neutral twins + reference answers and the RQ3
paraphrases) from annotation/variant_review.csv.

  python scripts/build_review_page.py

Writes outputs/label_pages/variant_review/index.html and items.json, published as a claude.ai artifact.
The page stores one shared decision per variant at reviews/<pid with ~ replaced by __>; both reviewers see
all decisions (this check is split between them, not blind). Export with export_variant_review.py.
"""

from __future__ import annotations

import argparse
import csv
import json

from common import OUTPUTS, ROOT, read_jsonl

TEMPLATE = ROOT / "scripts" / "templates" / "label_page_pilot.html"
BODY = ROOT / "scripts" / "templates" / "review_page_body.html"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", default="变体检查台")
    args = ap.parse_args()
    head = TEMPLATE.read_text(encoding="utf-8")
    cut = head.index('<div class="wrap">')          # keep the pilot page's head, fonts and styles
    head = head[:cut].replace("<title>试标标注台</title>", f"<title>{args.title}</title>")
    html = head + BODY.read_text(encoding="utf-8").replace("__TITLE__", args.title)

    with open(ROOT / "annotation" / "variant_review.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    zh_path = OUTPUTS / "annotation_zh" / "variant_review_zh.jsonl"
    zh = {r["pid"]: r for r in read_jsonl(zh_path) if not r.get("error")} if zh_path.exists() else {}
    keys = ["pid", "kind", "benchmark", "original", "variant", "reference_answer", "key_points", "checker_note",
            "reference_check"]
    data = []
    for r in rows:
        z = zh.get(r["pid"], {})
        # Use a translation only if it was made from the current text of the row.
        fresh = z.get("source") == [r["original"], r["variant"], r.get("reference_answer", ""), r.get("key_points", "")]
        data.append({**{k: r.get(k, "") for k in keys},
                     **{k: (z.get(k) or "") if fresh else "" for k in ("original_zh", "variant_zh", "reference_zh",
                                                                         "key_points_zh")}})
    out = OUTPUTS / "label_pages" / "variant_review"
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(html, encoding="utf-8", newline="\n")
    blob = "[\n" + ",\n".join(json.dumps(d, ensure_ascii=False) for d in data) + "\n]\n"
    (out / "items.json").write_text(blob, encoding="utf-8", newline="\n")
    print(f"{len(data)} rows ({sum(bool(d['variant_zh']) for d in data)} translated) -> {out}")


if __name__ == "__main__":
    main()
