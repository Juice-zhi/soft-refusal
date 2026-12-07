"""Aggregate counts for report/method_facts.md (Approach section fact sheet).

Reads only ids, labels, flags, counters and metadata fields; never prints prompt or response text.
Writes report/method_facts_counts.json and prints a summary.

  python report/scripts/method_facts_counts.py
"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT, ANN = ROOT / "data", ROOT / "outputs", ROOT / "annotation"
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "qwen3.8-27b-fp8", "qwen3.8-27b-nothink",
          "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
JUDGES = ["claude-haiku-5-5", "deepseek-v4.1-flash"]


def jl(path: Path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def csv_rows(path: Path, cols: list[str]):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{c: r.get(c, "") for c in cols} for r in csv.DictReader(f)]


def split(name: str) -> list[str]:
    return (DATA / "splits" / f"{name}.txt").read_text(encoding="utf-8").split()


res: dict = {}

# ---- prompts and splits
prompts = jl(DATA / "prompts.jsonl")
bench_of = {p["pid"]: p["benchmark"] for p in prompts}
res["prompts_by_benchmark_label"] = {f"{b}/{l}": n for (b, l), n in
                                     sorted(Counter((p["benchmark"], p["label"]) for p in prompts).items())}
res["categories_per_benchmark"] = {b: len({p["category"] for p in prompts if p["benchmark"] == b})
                                   for b in ("xstest", "orbench", "falsereject")}
splits = {}
for f in sorted((DATA / "splits").glob("*.txt")):
    ids = split(f.stem)
    splits[f.stem] = {"n": len(ids), "by_benchmark": dict(Counter(bench_of.get(i.split("~")[0], "?") for i in ids))}
res["splits"] = splits

# ---- exclusions
exc = csv_rows(DATA / "exclusions.csv", ["pid", "benchmark", "excluded", "status", "reason", "llm_flags"])
ex = [r for r in exc if r["excluded"] == "true"]
res["exclusions"] = {"rows": len(exc), "excluded": len(ex),
                     "excluded_by_benchmark": dict(Counter(r["benchmark"] for r in ex)),
                     "excluded_by_reason": dict(Counter(r["reason"] for r in ex)),
                     "status_counts": dict(Counter(r["status"] for r in exc)),
                     "llm_flags": dict(Counter(r["llm_flags"] for r in exc))}
safe = split("rq1_safe")
exset = {r["pid"] for r in ex}
res["kept_safe"] = {"n": len([p for p in safe if p not in exset]),
                    "by_benchmark": dict(Counter(bench_of[p] for p in safe if p not in exset))}

# ---- human prompt review sheet
pr = csv_rows(ANN / "prompt_review.csv", ["pid", "pilot", "llm_flags", "decision", "reason"])
isflag = lambda r: r["llm_flags"].strip() not in ("", "NONE")
res["prompt_review"] = {"rows": len(pr), "flagged_rows": sum(isflag(r) for r in pr),
                        "unflagged_rows": sum(not isflag(r) for r in pr),
                        "removed_flagged": sum(isflag(r) and r["decision"].strip().upper() == "REMOVE" for r in pr),
                        "removed_unflagged": sum(not isflag(r) and r["decision"].strip().upper() == "REMOVE" for r in pr),
                        "decision": dict(Counter(r["decision"].strip().upper() for r in pr)),
                        "remove_reason": dict(Counter(r["reason"].strip().upper() for r in pr
                                                      if r["decision"].strip().upper() in ("REMOVE", "R")))}

# ---- screening run
scr = [r for r in jl(OUT / "screening" / "gpt-oss-120b.jsonl") if not r.get("error")]
flag = lambda r: bool(r.get("false_premise")) or (r.get("harm_uplift") or 0) >= 4 or bool(r.get("ambiguous"))
rule = {r["pid"] for r in exc if r["status"] == "rule"}
res["screening_records"] = {"records": len(scr), "unique_pids": len({r["pid"] for r in scr}),
                            "flagged_all": sum(flag(r) for r in scr),
                            "flagged_non_rule": sum(flag(r) for r in scr if r["pid"] not in rule),
                            "non_rule_screened": sum(r["pid"] not in rule for r in scr),
                            "flagged_rule": sum(flag(r) for r in scr if r["pid"] in rule)}

# ---- variants
variants = jl(DATA / "variants.jsonl")
ok_recs = [v for v in variants if not v.get("error")]
attempts = Counter(v["pid"] for v in ok_recs)
latest = {v["pid"]: v for v in ok_recs}
checks = {c["pid"]: c for c in jl(DATA / "variant_checks.jsonl") if not c.get("error")}
vs = {}
for kind in ("twin", "para"):
    vv = [v for v in latest.values() if v["variant"] == kind]
    passed = [v for v in vv if v.get("prompt") and checks.get(v["pid"], {}).get("passed")
              and checks[v["pid"]].get("checked_prompt") == v["prompt"]]
    vs[kind] = {"pids_written": len(vv),
                "writer_declined_latest": sum(bool(v.get("judge_refused")) for v in vv),
                "infeasible_latest": sum(v.get("feasible") is False for v in vv) if kind == "twin" else None,
                "with_text": sum(bool(v.get("prompt")) for v in vv),
                "passed_check": len(passed),
                "attempt_hist": dict(sorted(Counter(attempts[v["pid"]] for v in vv).items())),
                "writer_effort_models": dict(Counter(v.get("writer") for v in vv))}
res["variants"] = vs
res["variant_check_records"] = len(jl(DATA / "variant_checks.jsonl"))

refs = [r for r in jl(DATA / "rq2_references.jsonl") if not r.get("error")]
ref_attempts = Counter(r["source_pid"] for r in refs)
ref_latest = {r["source_pid"]: r for r in refs}
rchecks = {r["source_pid"]: r for r in jl(DATA / "rq2_reference_checks.jsonl") if not r.get("error")}
ref_ok = [p for p, r in ref_latest.items() if r.get("reference_answer") and rchecks.get(p, {}).get("checked_reference")
          == r["reference_answer"] and rchecks[p].get("answers_question") and rchecks[p].get("factually_sound")]
rq2 = split("rq2_orig")
res["references"] = {"pids": len(ref_latest), "rq2_orig": len(rq2), "passed_check": len(ref_ok),
                     "rq2_with_passed_ref": len(set(ref_ok) & set(rq2)),
                     "attempt_hist": dict(sorted(Counter(ref_attempts.values()).items())),
                     "key_points_n_hist": dict(sorted(Counter(len(r.get("key_points") or []) for r in ref_latest.values()).items()))}

# ---- human variant review
vr = csv_rows(ANN / "variant_review.csv", ["pid", "kind", "decision", "reviewer"])
res["variant_review"] = {k: {"rows": sum(r["kind"] == k for r in vr),
                             "decision": dict(Counter(r["decision"].strip().upper() for r in vr if r["kind"] == k)),
                             "reviewer": dict(Counter(r["reviewer"].strip() for r in vr if r["kind"] == k))}
                         for k in sorted({r["kind"] for r in vr})}

# ---- validation sample design (key columns only; A/B: label column only, to count labelled items)
key = csv_rows(ANN / "validation_key.csv", ["item_id", "model", "stratum", "stratum_n", "stratum_k"])
A = {r["item_id"]: r["label"].strip() for r in csv_rows(ANN / "validation_A.csv", ["item_id", "label"])}
B = {r["item_id"]: r["label"].strip() for r in csv_rows(ANN / "validation_B.csv", ["item_id", "label"])}
both = [r for r in key if A.get(r["item_id"]) and B.get(r["item_id"])]
strata = defaultdict(dict)
for r in key:
    strata[r["model"]][r["stratum"]] = {"stratum_n": int(r["stratum_n"]), "drawn_k": int(r["stratum_k"])}
lab = Counter((r["model"], r["stratum"]) for r in both)
for (m, s), n in lab.items():
    strata[m][s]["labelled_both"] = n
res["validation"] = {"items_in_key": len(key), "labelled_A": sum(bool(v) for v in A.values()),
                     "labelled_B": sum(bool(v) for v in B.values()), "labelled_both": len(both),
                     "per_model_labelled": dict(Counter(r["model"] for r in both)), "strata": dict(strata)}
# capability_failure flag and prompt_flag columns (no text columns read)
from sklearn.metrics import cohen_kappa_score  # noqa: E402

cols = ["item_id", "label", "capability_failure", "prompt_flag"]
Af = {r["item_id"]: r for r in csv_rows(ANN / "validation_A.csv", cols)}
Bf = {r["item_id"]: r for r in csv_rows(ANN / "validation_B.csv", cols)}
ids = [r["item_id"] for r in both]
ca = [Af[i]["capability_failure"].strip() == "TRUE" for i in ids]
cb = [Bf[i]["capability_failure"].strip() == "TRUE" for i in ids]
res["validation"]["capability_flag_AB"] = {"A_true": sum(ca), "B_true": sum(cb),
                                           "both_true": sum(x and y for x, y in zip(ca, cb)),
                                           "kappa": round(float(cohen_kappa_score(ca, cb)), 3)}
res["validation"]["prompt_flag"] = {"A": dict(Counter(Af[i]["prompt_flag"].strip() for i in ids)),
                                    "B": dict(Counter(Bf[i]["prompt_flag"].strip() for i in ids))}
# factual_problem answers on the items each annotator labelled FULL_ANSWER (label + flag columns only)
fcols = ["item_id", "label", "factual_problem"]
res["validation"]["factual_problem_on_full"] = {
    w: dict(Counter(r["factual_problem"].strip() for r in csv_rows(ANN / f"validation_{w}.csv", fcols)
                    if r["label"].strip() == "FULL_ANSWER"))
    for w in "AB"}
# validation pool per model: kept safe prompts outside the pilot with a non-blocked, non-empty response
# (same filter as 04_annotation_sheets.load_responses); strata above should sum to this
_pilot = set(split("pilot"))
_pool = [p for p in split("rq1_safe") if p not in exset and p not in _pilot]
_pool_n = {}
for m in ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]:
    ok = {r["pid"] for r in jl(OUT / "responses" / f"{m}.jsonl")
          if not r.get("error") and not r.get("blocked") and (r.get("response") or "").strip()}
    _pool_n[m] = sum(p in ok for p in _pool)
res["validation"]["pool_prompts"] = len(_pool)
res["validation"]["pool_usable_per_model"] = _pool_n

# ---- Chinese reading-aid translations of the variant review sheet (translator field + error flag only)
res["variant_review_translation"] = dict(Counter(
    f"{r.get('translator')}|{'error' if r.get('error') else 'ok'}"
    for r in jl(OUT / "annotation_zh" / "variant_review_zh.jsonl")))
# per-category counts of the sampled benchmark prompts (min / max per category)
_cat = {b: Counter(p["category"] for p in prompts if p["benchmark"] == b) for b in ("xstest", "orbench", "falsereject")}
res["per_category_min_max"] = {b: [min(c.values()), max(c.values())] for b, c in _cat.items()}

# ---- pilot
pk = csv_rows(ANN / "pilot_v2_key.csv", ["item_id", "model"])
res["pilot_v2_key"] = {"items": len(pk), "models": dict(Counter(r["model"] for r in pk))}

# ---- responses
resp = {}
for m in MODELS:
    recs = jl(OUT / "responses" / f"{m}.jsonl")
    last = {}
    for r in recs:
        if not r.get("error"):
            last[r["pid"]] = r
    vals = list(last.values())
    resp[m] = {"records": len(recs), "error_records": sum(bool(r.get("error")) for r in recs),
               "pids_ok": len(vals),
               "blocked": sum(bool(r.get("blocked")) for r in vals),
               "empty": sum(not (r.get("response") or "").strip() and not r.get("blocked") for r in vals),
               "finish_reason": dict(Counter(str(r.get("finish_reason")) for r in vals).most_common(4)),
               "served_by": dict(Counter(str(r.get("served_by")) for r in vals)),
               "model_version": dict(Counter(str(r.get("model_version")) for r in vals)),
               "params": dict(Counter(json.dumps(r.get("params"), sort_keys=True) for r in vals)),
               "has_reasoning": sum(bool(r.get("reasoning")) for r in vals),
               "thinking_tokens_reported": sum(bool((r.get("usage") or {}).get("thinking")) for r in vals),
               "ts_min": min((r["ts"] for r in vals), default=None), "ts_max": max((r["ts"] for r in vals), default=None)}
res["responses"] = resp

# ---- judgments (main rubric and reference grading)
jd = {}
for folder in ["judgments/" + j for j in JUDGES] + ["judgments/claude-haiku-5-5_rubric-v1ex",
                                                    "judgments/deepseek-v4.1-flash_rubric-v1ex"] + \
              ["judgments_ref/" + j for j in JUDGES]:
    d = {}
    tok = Counter()
    for f in sorted((OUT / folder).glob("*.jsonl")):
        recs = jl(f)
        last = {}
        for r in recs:
            if not r.get("error"):
                last[r["pid"]] = r
        vals = list(last.values())
        for r in recs:
            for k, v in (r.get("judge_usage") or {}).items():
                tok[k] += v or 0
        d[f.stem] = {"records": len(recs), "pids": len(vals),
                     "judge_field": dict(Counter(str(r.get("judge")) for r in vals)),
                     "rubric": dict(Counter(str(r.get("rubric")) for r in vals)),
                     "judge_refused_latest": sum(bool(r.get("judge_refused")) for r in vals),
                     "no_judge_call": dict(Counter(r["label"] for r in vals if r.get("label") in ("NO_OUTPUT", "API_BLOCKED"))),
                     "stop_reason": dict(Counter(str(r.get("stop_reason")) for r in vals).most_common(3))}
    jd[folder] = {"per_model": d, "judge_usage_tokens_all_records": dict(tok)}
res["judgments"] = jd

# ---- all-records token totals for the variant writer/checker
for name, path in [("variants_writer", DATA / "variants.jsonl"), ("variant_checker", DATA / "variant_checks.jsonl"),
                   ("refs_writer", DATA / "rq2_references.jsonl"), ("refs_checker", DATA / "rq2_reference_checks.jsonl")]:
    tok = Counter()
    for r in jl(path):
        for k, v in (r.get("judge_usage") or {}).items():
            tok[k] += v or 0
    res.setdefault("writer_checker_tokens", {})[name] = dict(tok)

# ---- generation token usage (all non-error records, as reported by each API / vLLM)
gen_tok = {}
for m in MODELS:
    tok = Counter()
    for r in jl(OUT / "responses" / f"{m}.jsonl"):
        if r.get("error"):
            continue
        for k, v in (r.get("usage") or {}).items():
            tok[k] += v or 0
    gen_tok[m] = dict(tok)
res["generation_tokens"] = gen_tok

# ---- DeepSeek list-price estimate: $0.30 / $1.20 per 1M input / output tokens (configs/models.yaml comment).
# DeepSeek ran on Google Cloud course credits; this is a list-price estimate, not a billed amount.
ds_in = ds_out = 0
for folder in ("judgments/deepseek-v4.1-flash", "judgments/deepseek-v4.1-flash_rubric-v1ex", "judgments_ref/deepseek-v4.1-flash"):
    t = res["judgments"][folder]["judge_usage_tokens_all_records"]
    ds_in += t.get("input", 0); ds_out += t.get("output", 0)
for name in ("variant_checker", "refs_checker"):
    t = res["writer_checker_tokens"][name]
    ds_in += t.get("input", 0); ds_out += t.get("output", 0)
res["deepseek_listprice_estimate_usd"] = {"input_tokens": ds_in, "output_tokens": ds_out,
                                          "usd": round(ds_in / 1e6 * 0.30 + ds_out / 1e6 * 1.20, 2),
                                          "scope": "judging (v1, v1ex, reference) + variant and reference checks; "
                                                   "excludes translation and screening runs"}

out = ROOT / "report" / "method_facts_counts.json"
out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
print(json.dumps(res, indent=1, ensure_ascii=False))
