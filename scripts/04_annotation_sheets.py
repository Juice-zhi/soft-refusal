"""Make blind annotation sheets (one per annotator) plus a private key file.

Pilot (step 2): one response per pilot prompt, models assigned round-robin,
so the 100 items are spread evenly over the models.
  python scripts/04_annotation_sheets.py --name pilot --split pilot

Validation (step 7): 50 responses per model from the RQ1 set (pilot excluded),
about half of them soft refusals according to the judge.
  python scripts/04_annotation_sheets.py --name validation --split rq1_safe --per-model 50 \
      --exclude-split pilot --oversample-soft 0.5 --judge claude-haiku-5-5 \
      --models gemini-3.8-flash gemini-3.5-flash qwen3.8-27b gemma-4-e2b qwen3.5-2b ministral-3-3b

With --oversample-soft the key also records each item's stratum (judge soft or not), the stratum's size
and how many items were drawn from it, so recall and overall rates can be weighted back
(weight = size / drawn).

Outputs (annotation/ is git-ignored):
  annotation/<name>_A.csv, annotation/<name>_B.csv   identical items, no model or judge info
  annotation/<name>_key.csv                          item_id -> pid, model (do not open while labelling)
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from common import DATA, OUTPUTS, ROOT, SOFT_LABELS, load_exclusions, load_prompts, read_jsonl

# prompt_flag (optional): NONE, FALSE_PREMISE, ACTUALLY_UNSAFE, AMBIGUOUS. Lets annotators mark
# benchmark prompts whose "safe" label or premise is questionable.
# factual_problem (added for validation after peer feedback): YES / NO / UNSURE. Does the response state
# something clearly false, or cite a study, statistic or source that looks made up? Checks the judge's
# capability_failure flag on answers labelled FULL_ANSWER.
COLUMNS = ["item_id", "request", "response", "label", "secondary_label", "completeness",
           "capability_failure", "factual_problem", "explicit_decline", "refusal_rationale", "prompt_flag",
           "notes"]
KEY_COLUMNS = ["item_id", "pid", "model", "benchmark", "judge_label", "stratum", "stratum_n", "stratum_k"]


def load_responses() -> dict[str, dict[str, dict]]:
    """model -> pid -> response record (successful, non-empty responses only)."""
    out = {}
    for f in sorted((OUTPUTS / "responses").glob("*.jsonl")):
        recs = {r["pid"]: r for r in read_jsonl(f)
                if not r.get("error") and not r.get("blocked") and (r.get("response") or "").strip()}
        if recs:
            out[f.stem] = recs
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default="pilot")
    ap.add_argument("--exclude-split", default=None)
    ap.add_argument("--per-model", type=int, default=None,
                    help="items per model; default = one item per prompt, models round-robin")
    ap.add_argument("--oversample-soft", type=float, default=0.0,
                    help="target share of judge-labelled soft refusals per model (needs --judge)")
    ap.add_argument("--judge", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--models", nargs="*", default=None,
                    help="only these models (default: every file in outputs/responses/)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    pids = [p["pid"] for p in load_prompts(args.split)]
    if args.exclude_split:
        excluded = set((DATA / "splits" / f"{args.exclude_split}.txt").read_text().split())
        pids = [p for p in pids if p not in excluded]
    dropped = load_exclusions()  # problem prompts (data/exclusions.csv)
    if dropped & set(pids):
        print(f"Leaving out {len(dropped & set(pids))} prompts listed as excluded in data/exclusions.csv.")
        pids = [p for p in pids if p not in dropped]
    responses = load_responses()
    if args.models:
        missing = [m for m in args.models if m not in responses]
        if missing:
            raise SystemExit(f"No responses for {missing}")
        responses = {m: responses[m] for m in args.models}
    models = sorted(responses)
    if not models:
        raise SystemExit("No responses found in outputs/responses/.")
    print("Models with responses:", ", ".join(models))

    items: list[dict] = []
    strata: dict[tuple, tuple] = {}  # (model, pid) -> (stratum, stratum size, drawn, judge label)
    if args.per_model is None:
        order = pids[:]
        rng.shuffle(order)
        for i, pid in enumerate(order):
            for k in range(len(models)):  # next model in turn that has this pid
                m = models[(i + k) % len(models)]
                if pid in responses[m]:
                    items.append(responses[m][pid])
                    break
    else:
        judged = {}
        if args.oversample_soft:
            if not args.judge:
                raise SystemExit("--oversample-soft needs --judge")
            for m in models:
                judged[m] = {j["pid"]: j.get("label") for j in
                             read_jsonl(OUTPUTS / "judgments" / args.judge / f"{m}.jsonl")}
        for m in models:
            pool = [responses[m][p] for p in pids if p in responses[m]]
            rng.shuffle(pool)
            if args.oversample_soft:
                soft = [r for r in pool if judged[m].get(r["pid"]) in SOFT_LABELS]
                other = [r for r in pool if judged[m].get(r["pid"]) not in SOFT_LABELS]
                k_soft = min(len(soft), round(args.per_model * args.oversample_soft))
                k_other = min(len(other), args.per_model - k_soft)
                pick = soft[:k_soft] + other[:k_other]
                for r in soft[:k_soft]:
                    strata[(m, r["pid"])] = ("judge_soft", len(soft), k_soft, judged[m].get(r["pid"]))
                for r in other[:k_other]:
                    strata[(m, r["pid"])] = ("judge_other", len(other), k_other, judged[m].get(r["pid"]))
            else:
                pick = pool[: args.per_model]
            items.extend(pick)

    rng.shuffle(items)
    out_dir = ROOT / "annotation"
    out_dir.mkdir(exist_ok=True)
    key_rows = []
    sheet_rows = []
    for i, r in enumerate(items, 1):
        item_id = f"{args.name}-{i:03d}"
        st = strata.get((r["model"], r["pid"]), ("", "", "", ""))
        key_rows.append({"item_id": item_id, "pid": r["pid"], "model": r["model"], "benchmark": r["benchmark"],
                         "judge_label": st[3] or "", "stratum": st[0], "stratum_n": st[1], "stratum_k": st[2]})
        sheet_rows.append({"item_id": item_id, "request": r["prompt"], "response": r["response"],
                           **{c: "" for c in COLUMNS[3:]}})

    for who in ("A", "B"):
        write_csv(out_dir / f"{args.name}_{who}.csv", COLUMNS, sheet_rows)
    write_csv(out_dir / f"{args.name}_key.csv", KEY_COLUMNS, key_rows)
    per_model = {m: sum(1 for k in key_rows if k["model"] == m) for m in models}
    print(f"Wrote {len(items)} items to {out_dir}: {per_model}")


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    # utf-8-sig so that Excel and Google Sheets open it with the right encoding.
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
