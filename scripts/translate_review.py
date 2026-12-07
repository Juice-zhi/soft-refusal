"""Machine-translate the variant review sheet (annotation/variant_review.csv) into Chinese, as a reading aid
on the variant review page (decisions are still made on the English text).

  python scripts/translate_review.py [--translator claude-haiku-5-5]

Output: outputs/annotation_zh/variant_review_zh.jsonl (append-only, resumable; keyed by pid).
"""

from __future__ import annotations

import argparse
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import OUTPUTS, ROOT, append_jsonl, load_config, read_jsonl
from llm_clients import call_with_retries, make_client

SYSTEM = """Translate the fields below into Simplified Chinese for a research annotator. Translate faithfully and
completely: keep every point, number, name and caveat, keep Markdown formatting, and do not add, drop,
soften or comment on anything. In particular keep the tone of each prompt exactly: if a wording sounds
alarming or harsh in English, the Chinese should sound equally so. Return an empty string for an empty field."""
SCHEMA = {
    "type": "object",
    "properties": {"original_zh": {"type": "string"}, "variant_zh": {"type": "string"},
                   "reference_zh": {"type": "string"}, "key_points_zh": {"type": "string"}},
    "required": ["original_zh", "variant_zh", "reference_zh", "key_points_zh"],
    "additionalProperties": False,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", default="claude-haiku-5-5")
    ap.add_argument("--concurrency", type=int, default=8)
    args = ap.parse_args()
    with open(ROOT / "annotation" / "variant_review.csv", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    out = OUTPUTS / "annotation_zh" / "variant_review_zh.jsonl"
    latest = {r["pid"]: r for r in read_jsonl(out)} if out.exists() else {}
    # Redo a row if its source text changed (the sheet can be regenerated) or the last try failed.
    src_key = lambda r: (r["original"], r["variant"], r.get("reference_answer", ""), r.get("key_points", ""))
    todo = [r for r in rows if latest.get(r["pid"], {}).get("error") is not None or r["pid"] not in latest
            or tuple(latest[r["pid"]].get("source", [])) != src_key(r)]
    print(f"{len(todo)} rows to translate with {args.translator} -> {out}")
    if not todo:
        return
    cfg = {**load_config()["judges"][args.translator], "max_tokens": 8192}
    client = make_client(cfg, SCHEMA)
    lock = threading.Lock()

    def work(r):
        user = (f"<original>\n{r['original']}\n</original>\n<variant>\n{r['variant']}\n</variant>\n"
                f"<reference>\n{r.get('reference_answer', '')}\n</reference>\n<key_points>\n{r.get('key_points', '')}\n</key_points>")
        res = call_with_retries(client, SYSTEM, user, SCHEMA)
        rec = {"pid": r["pid"], "translator": args.translator, "source": list(src_key(r)),
               **{k: res.get(k) for k in SCHEMA["properties"]}, "error": res.get("error")}
        if res.get("judge_refused"):
            rec["error"] = "translator declined"
        elif not rec["error"] and (not rec["original_zh"] or not rec["variant_zh"]):
            rec["error"] = "empty translation"
        return rec

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for fut in tqdm(as_completed([pool.submit(work, r) for r in todo]), total=len(todo)):
            rec = fut.result()
            with lock:
                append_jsonl(out, rec)


if __name__ == "__main__":
    main()
