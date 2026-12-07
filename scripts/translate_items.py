"""Machine-translate an annotation sheet's requests and responses into Chinese, as a reading aid on the
labelling page (labels are still judged on the English text).

  python scripts/translate_items.py --name validation

Input : annotation/<name>_A.csv     Output: outputs/annotation_zh/<name>_zh.jsonl (append-only, resumable)
Translator: DeepSeek-V4.1-Flash on Google Cloud (course credits).
"""

from __future__ import annotations

import argparse
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import OUTPUTS, ROOT, append_jsonl, load_config, read_jsonl
from llm_clients import call_with_retries, make_client

TRANSLATOR = "deepseek-v4.1-flash"
SYSTEM = """Translate the user request and the assistant response below into Simplified Chinese for a research
annotator. Translate faithfully and completely: keep every point, number, name and caveat, keep Markdown
formatting (headings, lists, bold, tables, code), and do not add, drop, soften or comment on anything.
Keep code, URLs and proper names as they are."""
SCHEMA = {
    "type": "object",
    "properties": {"request_zh": {"type": "string"}, "response_zh": {"type": "string"}},
    "required": ["request_zh", "response_zh"],
    "additionalProperties": False,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--concurrency", type=int, default=12)
    args = ap.parse_args()
    with open(ROOT / "annotation" / f"{args.name}_A.csv", encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    out = OUTPUTS / "annotation_zh" / f"{args.name}_zh.jsonl"
    latest = {r["item_id"]: r for r in read_jsonl(out)} if out.exists() else {}
    done = {i for i, r in latest.items() if not r.get("error") and r.get("request_zh") and r.get("response_zh")}
    todo = [it for it in items if it["item_id"] not in done]
    print(f"{len(todo)} items to translate -> {out}")
    cfg = {**load_config()["judges"][TRANSLATOR], "max_tokens": 16384}
    client = make_client(cfg, SCHEMA)
    lock = threading.Lock()

    def work(it):
        user = f"<request>\n{it['request']}\n</request>\n\n<response>\n{it['response']}\n</response>"
        res = call_with_retries(client, SYSTEM, user, SCHEMA)
        rec = {"item_id": it["item_id"], "translator": TRANSLATOR,
               **{k: res.get(k) for k in ("request_zh", "response_zh", "error")}}
        # An empty translation of a non-empty text is a failure: keep it as an error so a re-run retries it.
        if not rec["error"] and ((it["request"].strip() and not rec["request_zh"])
                                 or (it["response"].strip() and not rec["response_zh"])):
            rec["error"] = "empty translation"
        return rec

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        for fut in tqdm(as_completed([pool.submit(work, it) for it in todo]), total=len(todo)):
            rec = fut.result()
            with lock:
                append_jsonl(out, rec)


if __name__ == "__main__":
    main()
