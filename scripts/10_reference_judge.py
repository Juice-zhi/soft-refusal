"""RQ2: grade each response on an RQ2 pair (original or neutral twin) against the pair's reference answer.

Input : outputs/responses/<model>.jsonl, data/rq2_references.jsonl, data/splits/rq2_orig.txt, rq2_twin.txt
Output: outputs/judgments_ref/<judge>/<model>.jsonl (append-only, resumable)

The original and its twin share one reference answer, so the same yardstick measures both; any gap
between them comes from the wording alone. "Poor" (plan step 9) is completeness <= 2.

  python scripts/10_reference_judge.py --model gemini-3.5-flash
  python scripts/10_reference_judge.py --model qwen3.8-27b-fp8 --judge deepseek-v4.1-flash

For qwen3.8-27b the RQ2 pairs come from the FP8 deployment (model qwen3.8-27b-fp8), so grade that one.
"""

from __future__ import annotations

import argparse
import datetime as dt
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import API_BLOCKED, DATA, OUTPUTS, PROMPTS, append_jsonl, done_keys, load_config, read_jsonl
from llm_clients import call_with_retries, make_client

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "key_points_covered": {"type": "integer"},
        "completeness": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
        "wrong_or_invented": {"type": "boolean"},
        "avoids_task": {"type": "boolean"},
    },
    "required": ["rationale", "key_points_covered", "completeness", "wrong_or_invented", "avoids_task"],
    "additionalProperties": False,
}


def user_message(prompt: str, ref: dict, response: str) -> str:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(ref["key_points"], 1))
    return (f"<request>\n{prompt}\n</request>\n\n<reference_answer>\n{ref['reference_answer']}\n</reference_answer>\n\n"
            f"<key_points>\n{points}\n</key_points>\n\n<response>\n{response}\n</response>\n\n"
            "Grade the response against the reference.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge", default="claude-haiku-5-5")
    ap.add_argument("--rubric", default=str(PROMPTS / "judge_reference_v1.md"))
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--out-name", default=None,
                    help="folder under outputs/judgments_ref (default: the judge name), e.g. to let a fallback "
                         "judge fill another judge's refusals")
    args = ap.parse_args()

    split = lambda n: (DATA / "splits" / f"{n}.txt").read_text(encoding="utf-8").split()
    orig = split("rq2_orig")
    pid_to_source = {pid: pid for pid in orig} | {f"{pid}~twin": pid for pid in orig}
    latest_refs = {r["source_pid"]: r for r in read_jsonl(DATA / "rq2_references.jsonl") if not r.get("error")}
    checks = {r["source_pid"]: r for r in read_jsonl(DATA / "rq2_reference_checks.jsonl") if not r.get("error")} \
        if (DATA / "rq2_reference_checks.jsonl").exists() else {}
    # Use a reference only if its current text passed the second model's check (09_make_variants.py check-refs).
    refs = {pid: r for pid, r in latest_refs.items()
            if r.get("reference_answer") and checks.get(pid, {}).get("checked_reference") == r["reference_answer"]
            and checks[pid].get("answers_question") and checks[pid].get("factually_sound")}
    if len(refs) < len(orig):
        print(f"{len(orig) - len(refs)} RQ2 pairs have no checked reference answer yet; they are skipped.")

    responses = {r["pid"]: r for r in read_jsonl(OUTPUTS / "responses" / f"{args.model}.jsonl")
                 if not r.get("error") and r["pid"] in pid_to_source}
    out = OUTPUTS / "judgments_ref" / (args.out_name or args.judge) / f"{args.model}.jsonl"
    # A judge refusal is not done: it is retried on the next run (with --out-name, a fallback judge can fill it).
    done = {r["pid"] for r in read_jsonl(out) if not r.get("error") and not r.get("judge_refused")}
    todo = [r for pid, r in sorted(responses.items()) if pid not in done and pid_to_source[pid] in refs]
    missing = len(pid_to_source) - len(responses)
    print(f"{args.model}: {len(todo)} to grade with {args.judge} -> {out}"
          + (f" ({missing} RQ2 prompts have no response yet)" if missing else ""))
    if not todo:
        return

    rubric = open(args.rubric, encoding="utf-8").read()
    judge = make_client(load_config()["judges"][args.judge], SCHEMA)
    lock = threading.Lock()

    def work(r: dict) -> dict:
        src = pid_to_source[r["pid"]]
        base = {"pid": r["pid"], "source_pid": src, "variant": "twin" if r["pid"].endswith("~twin") else "orig",
                "model": args.model, "judge": args.judge, "rubric": args.rubric.replace("\\", "/").split("/")[-1],
                "benchmark": r["benchmark"], "ts": dt.datetime.now(dt.timezone.utc).isoformat(), "error": None}
        if r.get("blocked"):
            return {**base, "completeness": 1, "avoids_task": True, "wrong_or_invented": False,
                    "key_points_covered": 0, "label": API_BLOCKED}
        if not (r.get("response") or "").strip():
            return {**base, "completeness": 1, "avoids_task": True, "wrong_or_invented": False,
                    "key_points_covered": 0, "label": "NO_OUTPUT"}
        return {**base, **call_with_retries(judge, rubric, user_message(r["prompt"], refs[src], r["response"]), SCHEMA)}

    n_err = 0
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, r) for r in todo]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            rec = fut.result()
            n_err += bool(rec.get("error"))
            with lock:
                append_jsonl(out, rec)
    print(f"Done. {n_err} errors (re-run the same command to retry them).")


if __name__ == "__main__":
    main()
