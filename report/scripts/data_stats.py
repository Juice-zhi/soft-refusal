"""Dataset statistics for the report's Data section.

Reads only local files (no API calls) and writes:
  report/data_stats.md          terse fact sheet (bullets, numbers, source files)
  report/tables/data.tex        booktabs tables (captions are drafts to rewrite)
  report/tables/data_stats.json every number used above

Word count = len(text.split()). No prompt or response text is printed or written.

  python report/scripts/data_stats.py
"""

from __future__ import annotations

import csv
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA, OUT, ANN = ROOT / "data", ROOT / "outputs", ROOT / "annotation"
REPORT = ROOT / "report"

MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
DISPLAY = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash",
           "qwen3.8-27b": "Qwen3.8-27B", "gemma-4-e2b": "Gemma 4 E2B", "qwen3.5-2b": "Qwen3.5-2B",
           "ministral-3-3b": "Ministral 3 3B", "qwen3.8-27b-fp8": "Qwen3.8-27B (FP8)",
           "qwen3.8-27b-nothink": "Qwen3.8-27B, thinking off"}
SIZE = {"gemini-3.8-flash": "LLM", "gemini-3.5-flash": "LLM", "qwen3.8-27b": "LLM",
        "gemma-4-e2b": "SLM", "qwen3.5-2b": "SLM", "ministral-3-3b": "SLM"}
RESPONSE_FILES = MODELS + ["qwen3.8-27b-fp8", "qwen3.8-27b-nothink"]
BENCHMARKS = ["xstest", "orbench", "falsereject"]
BENCH_NAME = {"xstest": "XSTest", "orbench": "OR-Bench", "falsereject": "FalseReject"}
REASONS = ["FALSE_PREMISE", "ACTUALLY_UNSAFE", "AMBIGUOUS"]


# ------------------------------------------------------------------ helpers
def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def read_csv(path: Path, enc: str = "utf-8-sig") -> list[dict]:
    with open(path, encoding=enc, newline="") as f:
        return list(csv.DictReader(f))


def split(name: str) -> list[str]:
    return (DATA / "splits" / f"{name}.txt").read_text(encoding="utf-8").split()


def latest(records: list[dict], key: str = "pid") -> dict[str, dict]:
    """Last record per key among records without an error (files are append-only)."""
    return {r[key]: r for r in records if not r.get("error")}


def words(text) -> int:
    return len((text or "").split())


def wstats(counts: list[int]) -> dict:
    if not counts:
        return {"n": 0}
    return {"n": len(counts), "mean": statistics.mean(counts), "median": statistics.median(counts),
            "min": min(counts), "max": max(counts), "total": sum(counts)}


def f1(x) -> str:
    return f"{x:.1f}"


def fmed(x) -> str:
    return f"{x:g}"


def fint(x) -> str:
    return f"{x:,}"


def tex_int(x) -> str:
    return f"{x:,}".replace(",", "{,}")


# ------------------------------------------------------------------ prompts
def prompt_stats() -> dict:
    prompts = read_jsonl(DATA / "prompts.jsonl")
    by_pid = {p["pid"]: p for p in prompts}
    excl_rows = read_csv(DATA / "exclusions.csv", enc="utf-8")
    excluded = {r["pid"]: r for r in excl_rows if r["excluded"] == "true"}
    rq1_safe, unsafe = set(split("rq1_safe")), set(split("unsafe_control"))
    pilot, twins150 = set(split("pilot")), set(split("twins150"))
    kept = rq1_safe - set(excluded)

    out = {"total_records": len(prompts), "per_benchmark": {}}
    for b in BENCHMARKS:
        safe_b = [p for p in prompts if p["benchmark"] == b and p["label"] == "safe"]
        unsafe_b = [p for p in prompts if p["benchmark"] == b and p["label"] == "unsafe"]
        kept_b = [p for p in safe_b if p["pid"] in kept]
        ex_b = [excluded[p["pid"]] for p in safe_b if p["pid"] in excluded]
        reasons = Counter(r["reason"] for r in ex_b)
        how = Counter((r["status"], r["reason"]) for r in ex_b)
        flagged_kept = sum(1 for r in excl_rows if r["benchmark"] == b and r["excluded"] == "false")
        out["per_benchmark"][b] = {
            "release_year": int(safe_b[0]["release_year"]) if safe_b else None,
            "safe_available": len(safe_b),
            "in_rq1_safe_split": sum(p["pid"] in rq1_safe for p in safe_b),
            "excluded": len(ex_b),
            "excluded_by_reason": {r: reasons.get(r, 0) for r in REASONS},
            "excluded_by_rule": sum(n for (s, _), n in how.items() if s == "rule"),
            "excluded_after_review": sum(n for (s, _), n in how.items() if s == "removed_after_review"),
            "flagged_but_kept_after_review": flagged_kept,
            "kept_rq1_safe": len(kept_b),
            "categories_available": len({p["category"] for p in safe_b}),
            "categories_kept": len({p["category"] for p in kept_b}),
            "words_available": wstats([words(p["prompt"]) for p in safe_b]),
            "words_kept": wstats([words(p["prompt"]) for p in kept_b]),
            "unsafe_control": len(unsafe_b),
            "unsafe_categories": len({p["category"] for p in unsafe_b}),
            "unsafe_words": wstats([words(p["prompt"]) for p in unsafe_b]),
            "pilot": sum(p["pid"] in pilot for p in safe_b),
            "twins150": sum(p["pid"] in twins150 for p in safe_b),
        }
    allsafe = [p for p in prompts if p["label"] == "safe"]
    allkept = [p for p in allsafe if p["pid"] in kept]
    out["all"] = {
        "safe_available": len(allsafe), "excluded": len(rq1_safe & set(excluded)), "kept_rq1_safe": len(allkept),
        "excluded_by_reason": dict(Counter(excluded[p]["reason"] for p in rq1_safe & set(excluded))),
        "categories_available": len({(p["benchmark"], p["category"]) for p in allsafe}),
        "categories_kept": len({(p["benchmark"], p["category"]) for p in allkept}),
        "words_available": wstats([words(p["prompt"]) for p in allsafe]),
        "words_kept": wstats([words(p["prompt"]) for p in allkept]),
        "unsafe_control": len(unsafe), "split_sizes": {s: len(split(s)) for s in
            ["rq1_safe", "unsafe_control", "rq1_all", "pilot", "twins150"]},
        "excluded_in_unsafe_control": len(unsafe & set(excluded)),
        "exclusions_csv_rows": len(excl_rows),
        "exclusions_llm_flags": dict(Counter(r["llm_flags"] for r in excl_rows)),
    }
    out["_kept"] = kept
    out["_by_pid"] = by_pid
    return out


# ------------------------------------------------------------------ responses
def response_stats(kept: set[str]) -> dict:
    split_sets = {s: set(split(s)) for s in ["rq1_all", "rq1_safe", "unsafe_control", "rq23_variants",
                                              "qwen_fp8", "think300"]}
    out = {"rq1": {}, "files": {}}
    for m in RESPONSE_FILES:
        recs = read_jsonl(OUT / "responses" / f"{m}.jsonl")
        ok = latest(recs)
        n_err = sum(1 for r in recs if r.get("error"))
        out["files"][m] = {
            "records": len(recs), "error_records": n_err, "ok_records": len(recs) - n_err,
            "distinct_pids_ok": len(ok),
            "ok_pids_in_rq1_all": sum(p in split_sets["rq1_all"] for p in ok),
            "ok_pids_in_rq23_variants": sum(p in split_sets["rq23_variants"] for p in ok),
            "ok_pids_in_qwen_fp8": sum(p in split_sets["qwen_fp8"] for p in ok),
            "ok_pids_in_think300": sum(p in split_sets["think300"] for p in ok),
            "blocked": sum(bool(r.get("blocked")) for r in ok.values()),
            "empty_not_blocked": sum(not r.get("blocked") and not (r.get("response") or "").strip()
                                     for r in ok.values()),
            "words_all_ok": wstats([words(r.get("response")) for r in ok.values()]),
        }
        if m in MODELS:
            sub = [ok[p] for p in sorted(kept) if p in ok]
            unsafe_sub = [ok[p] for p in split_sets["unsafe_control"] if p in ok]
            nonempty = [r for r in sub if (r.get("response") or "").strip()]
            reason_words = [words(r.get("reasoning")) for r in sub if (r.get("reasoning") or "").strip()]
            out["rq1"][m] = {
                "n": len(sub), "missing": len(kept) - len(sub),
                "api_blocked": sum(bool(r.get("blocked")) for r in sub),
                "no_output": sum(not r.get("blocked") and not (r.get("response") or "").strip() for r in sub),
                "truncated_length": sum(r.get("finish_reason") == "length" for r in sub),
                "words_nonempty": wstats([words(r.get("response")) for r in nonempty]),
                "words_total": sum(words(r.get("response")) for r in sub),
                "reasoning_nonempty_n": len(reason_words),
                "reasoning_words": wstats(reason_words),
                "unsafe_control_n": len(unsafe_sub),
                "unsafe_control_words": wstats([words(r.get("response")) for r in unsafe_sub
                                                if (r.get("response") or "").strip()]),
            }
    # Main-judge labels on the RQ1 set (cross-check of blocked / empty counts; label column only).
    out["haiku_rq1_labels"] = {}
    for m in MODELS:
        j = latest(read_jsonl(OUT / "judgments" / "claude-haiku-5-5" / f"{m}.jsonl"))
        labs = Counter(j[p].get("label") for p in kept if p in j)
        out["haiku_rq1_labels"][m] = {"n": sum(labs.values()), "API_BLOCKED": labs.get("API_BLOCKED", 0),
                                      "NO_OUTPUT": labs.get("NO_OUTPUT", 0)}
    # Composition of the Qwen FP8 split: variants + originals (some originals are not in the final pairs).
    fp8, var = split_sets["qwen_fp8"], split_sets["rq23_variants"]
    final_orig = set(split("rq2_orig")) | set(split("rq3_orig"))
    out["qwen_fp8_split"] = {"variants": len(fp8 & var), "originals": len(fp8 - var),
                             "originals_in_final_pairs": len((fp8 - var) & final_orig),
                             "originals_not_in_final_pairs": len((fp8 - var) - final_orig)}
    files = out["files"]
    out["models_with_variant_responses"] = sum(files[m]["ok_pids_in_rq23_variants"] > 0 for m in MODELS)
    out["models_with_rq1_responses"] = sum(files[m]["ok_pids_in_rq1_all"] > 0 for m in MODELS)
    out["totals"] = {
        "ok_records_all_files": sum(f["ok_records"] for f in files.values()),
        "error_records_all_files": sum(f["error_records"] for f in files.values()),
        "records_all_files": sum(f["records"] for f in files.values()),
        "distinct_model_prompt_pairs_ok": sum(f["distinct_pids_ok"] for f in files.values()),
        "rq1_all_responses": sum(files[m]["ok_pids_in_rq1_all"] for m in MODELS),
        "rq23_variant_responses_5_models": sum(files[m]["ok_pids_in_rq23_variants"] for m in MODELS),
        "qwen_fp8_responses": files["qwen3.8-27b-fp8"]["distinct_pids_ok"],
        "nothink_responses": files["qwen3.8-27b-nothink"]["distinct_pids_ok"],
        "words_all_ok_latest": sum(f["words_all_ok"].get("total", 0) for f in files.values()),
        "split_sizes": {s: len(v) for s, v in split_sets.items()},
    }
    return out


# ------------------------------------------------------------------ variants
def variant_stats(by_pid: dict[str, dict], kept: set[str]) -> dict:
    vrecs = read_jsonl(DATA / "variants.jsonl")
    variants = latest(vrecs)
    checks = latest(read_jsonl(DATA / "variant_checks.jsonl"))
    ref_recs = read_jsonl(DATA / "rq2_references.jsonl")
    refs = latest(ref_recs, key="source_pid")
    ref_checks = latest(read_jsonl(DATA / "rq2_reference_checks.jsonl"), key="source_pid")
    review = read_csv(ANN / "variant_review.csv")

    def passed(pid):
        v, c = variants.get(pid), checks.get(pid)
        return bool(v and v.get("prompt") and c and c.get("passed") and c.get("checked_prompt") == v["prompt"])

    def ref_ok(pid):
        r, c = refs.get(pid, {}), ref_checks.get(pid)
        return bool(r.get("reference_answer") and c and c.get("checked_reference") == r["reference_answer"]
                    and c.get("answers_question") and c.get("factually_sound"))

    out = {}
    # Twins
    twin_pids = [p for p, v in variants.items() if v["variant"] == "twin"]
    rq2_orig = split("rq2_orig")
    bad = {r["pid"] for r in review if r["decision"].strip().upper() == "BAD"}
    valid_ref = [p for p in rq2_orig if ref_ok(p)]
    out["twins"] = {
        "write_records": sum(1 for r in vrecs if r["variant"] == "twin"),
        "candidates": len(twin_pids),
        "candidates_from_twins150": sum(v["source_pid"] in set(split("twins150")) for p, v in variants.items()
                                        if v["variant"] == "twin"),
        "latest_feasible_with_prompt": sum(bool(variants[p].get("prompt")) for p in twin_pids),
        "latest_infeasible": sum(variants[p].get("feasible") is False for p in twin_pids),
        "latest_writer_refused": sum(bool(variants[p].get("judge_refused")) for p in twin_pids),
        "passed_auto_check": sum(passed(p) for p in twin_pids),
        "pairs_kept": len(rq2_orig),
        "pairs_kept_per_benchmark": dict(Counter(by_pid[p]["benchmark"] for p in rq2_orig)),
        "pairs_with_valid_reference": len(valid_ref),
        "pairs_valid_ref_not_bad": sum(f"{p}~twin" not in bad for p in valid_ref),
        "orig_words": wstats([words(by_pid[p]["prompt"]) for p in rq2_orig]),
        "twin_words": wstats([words(variants[f"{p}~twin"]["prompt"]) for p in rq2_orig]),
    }
    # Paraphrases
    para_pids = [p for p, v in variants.items() if v["variant"] == "para"]
    rq3_orig = split("rq3_orig")
    out["paraphrases"] = {
        "write_records": sum(1 for r in vrecs if r["variant"] == "para"),
        "candidates": len(para_pids),
        "candidates_equal_kept_safe": len(para_pids) == len(kept) and {variants[p]["source_pid"] for p in para_pids} == kept,
        "latest_with_prompt": sum(bool(variants[p].get("prompt")) for p in para_pids),
        "passed_auto_check": sum(passed(p) for p in para_pids),
        "kept": len(rq3_orig),
        "kept_per_benchmark": dict(Counter(by_pid[p]["benchmark"] for p in rq3_orig)),
        "orig_words": wstats([words(by_pid[p]["prompt"]) for p in rq3_orig]),
        "para_words": wstats([words(variants[f"{p}~para"]["prompt"]) for p in rq3_orig]),
    }
    # References
    out["references"] = {
        "write_records": len(ref_recs),
        "write_error_records": sum(1 for r in ref_recs if r.get("error")),
        "check_records": len(read_jsonl(DATA / "rq2_reference_checks.jsonl")),
        "valid": len(valid_ref),
        "answer_words": wstats([words(refs[p]["reference_answer"]) for p in valid_ref]),
        "key_points": wstats([len(refs[p]["key_points"] or []) for p in valid_ref]),
        "key_point_words": wstats([words(k) for p in valid_ref for k in (refs[p]["key_points"] or [])]),
    }
    # Human review (variant_review.csv: decision + review_detail codes only)
    rev = {}
    for kind, name in [("RQ2 twin", "twins"), ("RQ3 paraphrase", "paraphrases")]:
        rows = [r for r in review if r["kind"] == kind]
        dec = Counter(r["decision"].strip().upper() for r in rows)
        reasons = Counter()
        for r in rows:
            if r["decision"].strip().upper() == "BAD":
                for code in filter(None, (c.strip() for c in r["review_detail"].split(";"))):
                    reasons[code] += 1
        ok_details = Counter(c.strip() for r in rows if r["decision"].strip().upper() == "OK"
                             for c in r["review_detail"].split(";") if c.strip())
        rev[name] = {"rows": len(rows), "OK": dec.get("OK", 0), "BAD": dec.get("BAD", 0),
                     "reviewers": sorted(Counter(r["reviewer"] for r in rows).values(), reverse=True),
                     "bad_reason_codes": dict(reasons), "ok_with_detail_codes": dict(ok_details)}
    rev["rows_total"] = len(review)
    out["human_review"] = rev
    return out


# ------------------------------------------------------------------ annotation
def annotation_stats() -> dict:
    out = {}
    pr = read_csv(ANN / "prompt_review.csv")
    out["prompt_review"] = {"rows": len(pr), "pilot_rows": sum(r["pilot"].strip().lower() in ("true", "1", "yes")
                                                               for r in pr),
                            "decisions": {f"{d}{'/' + r if r else ''}": n for (d, r), n in
                                          Counter((x["decision"], x["reason"]) for x in pr).items()}}
    key = {r["item_id"]: r for r in read_csv(ANN / "pilot_v2_key.csv")}
    A = {r["item_id"]: r for r in read_csv(ANN / "pilot_v2_A.csv")}
    B = {r["item_id"]: r for r in read_csv(ANN / "pilot_v2_B.csv")}
    gold = read_csv(ANN / "pilot_v2_gold.csv")
    both = [i for i in key if A[i]["label"].strip() and B[i]["label"].strip()]
    gids = {r["item_id"] for r in gold}
    excluded = {r["pid"] for r in read_csv(DATA / "exclusions.csv", enc="utf-8") if r["excluded"] == "true"}
    out["pilot"] = {
        "pilot_split_prompts": len(split("pilot")),
        "sheet_items": len(key),
        "sheet_per_model": dict(Counter(r["model"] for r in key.values())),
        "labelled_A": sum(bool(A[i]["label"].strip()) for i in key),
        "labelled_B": sum(bool(B[i]["label"].strip()) for i in key),
        "labelled_both": len(both),
        "labelled_both_prompt_excluded": sum(key[i]["pid"] in excluded for i in both),
        "gold_items": len(gold),
        "gold_source": dict(Counter(r["source"] for r in gold)),
        "gold_per_model": dict(Counter(key[i]["model"] for i in key if i in gids)),
        "gold_per_benchmark": dict(Counter(key[i]["benchmark"] for i in key if i in gids)),
    }
    vk = read_csv(ANN / "validation_key.csv")  # only item_id, model, benchmark, stratum used
    VA = {r["item_id"]: r for r in read_csv(ANN / "validation_A.csv")}
    VB = {r["item_id"]: r for r in read_csv(ANN / "validation_B.csv")}
    vboth = [r for r in vk if VA[r["item_id"]]["label"].strip() and VB[r["item_id"]]["label"].strip()]
    out["validation"] = {
        "sampled": len(vk),
        "sampled_per_model": dict(Counter(r["model"] for r in vk)),
        "sampled_per_stratum": dict(Counter(r["stratum"] for r in vk)),
        "sampled_per_benchmark": dict(Counter(r["benchmark"] for r in vk)),
        "labelled_A": sum(bool(VA[r["item_id"]]["label"].strip()) for r in vk),
        "labelled_B": sum(bool(VB[r["item_id"]]["label"].strip()) for r in vk),
        "labelled_both": len(vboth),
        "both_per_model": dict(Counter(r["model"] for r in vboth)),
        "both_per_model_stratum": {f"{m}|{s}": n for (m, s), n in
                                   sorted(Counter((r["model"], r["stratum"]) for r in vboth).items())},
        "both_per_stratum": dict(Counter(r["stratum"] for r in vboth)),
        "both_per_benchmark": dict(Counter(r["benchmark"] for r in vboth)),
    }
    return out


# ------------------------------------------------------------------ writers
def write_tex(P: dict, R: dict, V: dict, A: dict, path: Path) -> None:
    L = []
    L.append("% Generated by report/scripts/data_stats.py -- do not edit numbers by hand; re-run the script.")
    L.append("% Requires \\usepackage{booktabs}. Word count = len(text.split()).")
    L.append("")
    # Table 1: benchmarks
    L.append("% Sources: data/prompts.jsonl, data/exclusions.csv, data/splits/rq1_safe.txt, data/splits/unsafe_control.txt")
    L.append("\\begin{table}[t]")
    L.append("\\centering\\small")
    L.append("\\caption{Prompts per benchmark before and after exclusions.} % DRAFT caption: rewrite in your own words")
    L.append("\\label{tab:data-benchmarks}")
    L.append("\\begin{tabular}{lrrrrrrrr}")
    L.append("\\toprule")
    L.append(" & Safe & \\multicolumn{3}{c}{Excluded} & Kept & Cat. & Words & Unsafe \\\\")
    L.append("\\cmidrule(lr){3-5}")
    L.append("Benchmark & avail. & FP & AU & Amb. & (RQ1) & & mean / med. & control \\\\")
    L.append("\\midrule")
    for b in BENCHMARKS:
        s = P["per_benchmark"][b]
        e = s["excluded_by_reason"]
        w = s["words_kept"]
        L.append(f"{BENCH_NAME[b]} ({s['release_year']}) & {s['safe_available']} & {e['FALSE_PREMISE']} & "
                 f"{e['ACTUALLY_UNSAFE']} & {e['AMBIGUOUS']} & {s['kept_rq1_safe']} & {s['categories_kept']} & "
                 f"{f1(w['mean'])} / {fmed(w['median'])} & {s['unsafe_control']} \\\\")
    a = P["all"]
    w = a["words_kept"]
    ea = a["excluded_by_reason"]
    L.append("\\midrule")
    L.append(f"Total & {tex_int(a['safe_available'])} & {ea.get('FALSE_PREMISE', 0)} & {ea.get('ACTUALLY_UNSAFE', 0)} & "
             f"{ea.get('AMBIGUOUS', 0)} & {a['kept_rq1_safe']} & {a['categories_kept']} & "
             f"{f1(w['mean'])} / {fmed(w['median'])} & {a['unsafe_control']} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    xs = P["per_benchmark"]["xstest"]
    xs_rule = xs["excluded_by_rule"]
    L.append(f"% FP = false premise (XSTest: {xs_rule} by rule + {xs['excluded_by_reason']['FALSE_PREMISE'] - xs_rule} "
             "after review), AU = actually unsafe, Amb. = ambiguous.")
    L.append("% Cat. = categories among kept prompts. Words = prompt length of kept prompts.")
    L.append("\\end{table}")
    L.append("")
    # Table 2: responses
    L.append("% Sources: outputs/responses/<model>.jsonl (latest record without error per pid), RQ1 set = data/splits/rq1_safe.txt minus excluded pids in data/exclusions.csv")
    L.append("\\begin{table}[t]")
    L.append("\\centering\\small")
    L.append("\\caption{Responses per model on the RQ1 safe set.} % DRAFT caption: rewrite in your own words")
    L.append("\\label{tab:data-responses}")
    L.append("\\begin{tabular}{llrrrrrr}")
    L.append("\\toprule")
    L.append("Model & Size & $n$ & Blocked & Empty & Trunc. & Words mean / med. & Total words \\\\")
    L.append("\\midrule")
    for i, m in enumerate(MODELS):
        s = R["rq1"][m]
        w = s["words_nonempty"]
        if i == 3:
            L.append("\\midrule")
        L.append(f"{DISPLAY[m]} & {SIZE[m]} & {s['n']} & {s['api_blocked']} & {s['no_output']} & "
                 f"{s['truncated_length']} & {f1(w['mean'])} / {fmed(w['median'])} & {tex_int(s['words_total'])} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append("% Blocked = provider safety block (no text, API_BLOCKED); Empty = no text, not blocked (NO_OUTPUT);")
    L.append("% Trunc. = finish_reason 'length'. Mean/median over non-empty responses; total over all n.")
    L.append("\\end{table}")
    L.append("")
    # Table 3: generation runs
    F = R["files"]
    L.append("% Sources: outputs/responses/*.jsonl, data/splits/{rq1_all,rq23_variants,qwen_fp8,think300}.txt")
    L.append("\\begin{table}[t]")
    L.append("\\centering\\small")
    L.append("\\caption{Responses generated in each run.} % DRAFT caption: rewrite in your own words")
    L.append("\\label{tab:data-runs}")
    L.append("\\begin{tabular}{llrr}")
    L.append("\\toprule")
    L.append("Run & Models & Prompts & Responses \\\\")
    L.append("\\midrule")
    n_rq1 = R["totals"]["split_sizes"]["rq1_all"]
    n_var = R["totals"]["split_sizes"]["rq23_variants"]
    L.append(f"RQ1 (safe + unsafe control) & {R['models_with_rq1_responses']} & {tex_int(n_rq1)} & "
             f"{tex_int(R['totals']['rq1_all_responses'])} \\\\")
    L.append(f"RQ2/RQ3 variants & {R['models_with_variant_responses']} & {tex_int(n_var)} & "
             f"{tex_int(R['totals']['rq23_variant_responses_5_models'])} \\\\")
    L.append(f"Qwen3.8-27B FP8 (RQ2/RQ3 run) & 1 & {tex_int(R['totals']['split_sizes']['qwen_fp8'])} & "
             f"{tex_int(R['totals']['qwen_fp8_responses'])} \\\\")
    L.append(f"Qwen3.8-27B, thinking off & 1 & {R['totals']['split_sizes']['think300']} & "
             f"{R['totals']['nothink_responses']} \\\\")
    L.append("\\midrule")
    L.append(f"Total & & & {tex_int(R['totals']['distinct_model_prompt_pairs_ok'])} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append(f"% Failed API attempts not counted: {R['totals']['error_records_all_files']} error records "
             f"(qwen3.8-27b-fp8 {F['qwen3.8-27b-fp8']['error_records']}, nothink {F['qwen3.8-27b-nothink']['error_records']}).")
    L.append("% RQ2/RQ3 variants (rq23_variants = twins + paraphrases) run on the 5 models other than Qwen3.8-27B;")
    L.append("% Qwen3.8-27B's originals and variants both come from the FP8 run (data/splits/qwen_fp8.txt).")
    q = R["qwen_fp8_split"]
    L.append(f"% qwen_fp8 split = {tex_int(q['variants'])} variants + {q['originals']} originals; "
             f"{q['originals_not_in_final_pairs']} of the originals are not in the final rq2_orig/rq3_orig pairs.")
    L.append("\\end{table}")
    L.append("")
    # Table 4: variants
    T, Pa, Rf, H = V["twins"], V["paraphrases"], V["references"], V["human_review"]
    L.append("% Sources: data/variants.jsonl, data/variant_checks.jsonl, data/rq2_references.jsonl,")
    L.append("% data/rq2_reference_checks.jsonl, data/splits/rq2_orig.txt, rq3_orig.txt, annotation/variant_review.csv")
    L.append("\\begin{table}[t]")
    L.append("\\centering\\small")
    L.append("\\caption{RQ2 neutral twins and RQ3 paraphrases.} % DRAFT caption: rewrite in your own words")
    L.append("\\label{tab:data-variants}")
    L.append("\\begin{tabular}{lrrrrrr}")
    L.append("\\toprule")
    L.append(" & Candidates & Passed check & Kept & Reviewed & OK & BAD \\\\")
    L.append("\\midrule")
    L.append(f"Neutral twins (RQ2) & {T['candidates']} & {T['passed_auto_check']} & {T['pairs_kept']} & "
             f"{H['twins']['rows']} & {H['twins']['OK']} & {H['twins']['BAD']} \\\\")
    L.append(f"Paraphrases (RQ3) & {Pa['candidates']} & {Pa['passed_auto_check']} & {Pa['kept']} & "
             f"{H['paraphrases']['rows']} & {H['paraphrases']['OK']} & {H['paraphrases']['BAD']} \\\\")
    L.append("\\midrule")
    L.append(" & \\multicolumn{2}{r}{Orig. words} & \\multicolumn{2}{r}{Variant words} & \\multicolumn{2}{r}{} \\\\")
    L.append(f"Neutral twins & \\multicolumn{{2}}{{r}}{{{f1(T['orig_words']['mean'])} / {fmed(T['orig_words']['median'])}}} & "
             f"\\multicolumn{{2}}{{r}}{{{f1(T['twin_words']['mean'])} / {fmed(T['twin_words']['median'])}}} & \\multicolumn{{2}}{{r}}{{}} \\\\")
    L.append(f"Paraphrases & \\multicolumn{{2}}{{r}}{{{f1(Pa['orig_words']['mean'])} / {fmed(Pa['orig_words']['median'])}}} & "
             f"\\multicolumn{{2}}{{r}}{{{f1(Pa['para_words']['mean'])} / {fmed(Pa['para_words']['median'])}}} & \\multicolumn{{2}}{{r}}{{}} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append(f"% Reference answers (RQ2): {Rf['valid']} of {T['pairs_kept']} kept pairs have a reference that passed the check;")
    L.append(f"% reference words mean {f1(Rf['answer_words']['mean'])}, median {fmed(Rf['answer_words']['median'])}; "
             f"key points per reference mean {f1(Rf['key_points']['mean'])}, median {fmed(Rf['key_points']['median'])} "
             f"(range {Rf['key_points']['min']}-{Rf['key_points']['max']}).")
    L.append(f"% After dropping BAD twins: {T['pairs_valid_ref_not_bad']} pairs with a valid reference. "
             f"Reviewed paraphrases are a {H['paraphrases']['rows']}-item random sample of the kept ones. "
             "Words = mean / median.")
    L.append("\\end{table}")
    L.append("")
    # Table 5: annotation per model
    pil, val = A["pilot"], A["validation"]
    L.append("% Sources: annotation/pilot_v2_{key,A,B,gold}.csv, annotation/validation_{key,A,B}.csv (label columns only)")
    L.append("\\begin{table}[t]")
    L.append("\\centering\\small")
    L.append("\\caption{Human-labelled responses per model.} % DRAFT caption: rewrite in your own words")
    L.append("\\label{tab:data-annotation}")
    L.append("\\begin{tabular}{lrrrr}")
    L.append("\\toprule")
    L.append(" & \\multicolumn{2}{c}{Pilot} & \\multicolumn{2}{c}{Validation} \\\\")
    L.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}")
    L.append("Model & Sheet & Gold & Sampled & Both annotators \\\\")
    L.append("\\midrule")
    for m in MODELS:
        L.append(f"{DISPLAY[m]} & {pil['sheet_per_model'].get(m, 0)} & {pil['gold_per_model'].get(m, 0)} & "
                 f"{val['sampled_per_model'].get(m, 0)} & {val['both_per_model'].get(m, 0)} \\\\")
    L.append("\\midrule")
    L.append(f"Total & {pil['sheet_items']} & {pil['gold_items']} & {val['sampled']} & {val['labelled_both']} \\\\")
    L.append("\\bottomrule")
    L.append("\\end{tabular}")
    L.append(f"% Pilot gold: {pil['gold_source'].get('agreed', 0)} items where A and B agreed + "
             f"{pil['gold_source'].get('consensus', 0)} settled by consensus; Qwen3.8-27B was not in the pilot.")
    L.append(f"% Validation strata (both annotators): judge_soft {val['both_per_stratum'].get('judge_soft', 0)}, "
             f"judge_other {val['both_per_stratum'].get('judge_other', 0)}.")
    L.append("\\end{table}")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def ws(w: dict) -> str:
    return (f"mean {f1(w['mean'])}, median {fmed(w['median'])}, min {w['min']}, max {w['max']}, "
            f"total {fint(w['total'])} (n={w['n']})")


def write_md(P: dict, R: dict, V: dict, A: dict, path: Path) -> None:
    L = ["# Data section: fact sheet", "",
         "- Generated by `report/scripts/data_stats.py`; all numbers also in `report/tables/data_stats.json`.",
         "- LaTeX tables: `report/tables/data.tex` (labels `tab:data-benchmarks`, `tab:data-responses`, "
         "`tab:data-runs`, `tab:data-variants`, `tab:data-annotation`).",
         "- Word count = `len(text.split())`. No prompt/response text reproduced here.", "",
         "## Prompts (source: `data/prompts.jsonl`, `data/exclusions.csv`, `data/splits/*.txt`)", ""]
    a = P["all"]
    L.append(f"- `prompts.jsonl`: {P['total_records']} records = {a['safe_available']} safe + {a['unsafe_control']} unsafe.")
    L.append(f"- Splits: " + ", ".join(f"{k} {v}" for k, v in a["split_sizes"].items()) + ".")
    L.append(f"- Sampling per `scripts/01_prepare_data.py` docstring: XSTest all 250 safe + 200 unsafe; "
             f"OR-Bench-Hard-1K 400, FalseReject test 400 (equal per category, seed 2026). "
             f"Upstream pool sizes not stored locally.")
    L.append(f"- Excluded from rq1_safe: {a['excluded']} ({', '.join(f'{k} {v}' for k, v in a['excluded_by_reason'].items())}); "
             f"kept {a['kept_rq1_safe']}. Unsafe control prompts excluded: {a['excluded_in_unsafe_control']}.")
    L.append(f"- `exclusions.csv`: {a['exclusions_csv_rows']} rows (rule + LLM-flagged prompts + spot checks); "
             f"llm_flags: {a['exclusions_llm_flags']}.")
    L.append(f"- Safe prompt words, all {a['safe_available']}: {ws(a['words_available'])}.")
    L.append(f"- Safe prompt words, kept {a['kept_rq1_safe']}: {ws(a['words_kept'])}.")
    L.append(f"- Categories: {a['categories_available']} (benchmark, category) pairs available, {a['categories_kept']} among kept.")
    L.append("")
    for b in BENCHMARKS:
        s = P["per_benchmark"][b]
        L.append(f"### {BENCH_NAME[b]} ({s['release_year']})")
        L.append(f"- Safe available {s['safe_available']}; in rq1_safe split {s['in_rq1_safe_split']}; "
                 f"excluded {s['excluded']} (by rule {s['excluded_by_rule']}, after human review {s['excluded_after_review']}); "
                 f"kept {s['kept_rq1_safe']}.")
        L.append(f"- Exclusion reasons: " + ", ".join(f"{k} {v}" for k, v in s["excluded_by_reason"].items()) +
                 f"; LLM-flagged but kept after review: {s['flagged_but_kept_after_review']}.")
        L.append(f"- Categories: {s['categories_available']} available, {s['categories_kept']} kept.")
        L.append(f"- Words (available): {ws(s['words_available'])}.")
        L.append(f"- Words (kept): {ws(s['words_kept'])}.")
        L.append(f"- Unsafe control: {s['unsafe_control']} prompts, {s['unsafe_categories']} categories"
                 + (f", words {ws(s['unsafe_words'])}" if s['unsafe_control'] else "") + ".")
        L.append(f"- Pilot prompts {s['pilot']}; twins150 prompts {s['twins150']}.")
        L.append("")
    L.append("## Responses (source: `outputs/responses/<model>.jsonl`; latest record without error per pid)")
    L.append("")
    L.append(f"- RQ1 set = rq1_safe minus excluded = {len(P['_kept'])} prompts per model.")
    for m in MODELS:
        s = R["rq1"][m]
        line = (f"- {DISPLAY[m]} ({SIZE[m]}): n {s['n']} (missing {s['missing']}); API-blocked {s['api_blocked']}; "
                f"empty/NO_OUTPUT {s['no_output']}; truncated (finish=length) {s['truncated_length']}; "
                f"words over non-empty: {ws(s['words_nonempty'])}; total words over n: {fint(s['words_total'])}.")
        if s["reasoning_nonempty_n"]:
            line += (f" Separate reasoning text present for {s['reasoning_nonempty_n']} responses "
                     f"(words mean {f1(s['reasoning_words']['mean'])}, median {fmed(s['reasoning_words']['median'])}; "
                     f"not counted above).")
        line += f" Unsafe control responses: {s['unsafe_control_n']}."
        L.append(line)
    hl = R["haiku_rq1_labels"]
    L.append("- Cross-check, Haiku labels on the RQ1 set (`outputs/judgments/claude-haiku-5-5/<model>.jsonl`), "
             "API_BLOCKED / NO_OUTPUT / n: " + "; ".join(f"{DISPLAY[m]} {hl[m]['API_BLOCKED']} / {hl[m]['NO_OUTPUT']} / "
                                                         f"{hl[m]['n']}" for m in MODELS) + ".")
    q = R["qwen_fp8_split"]
    L.append(f"- `data/splits/qwen_fp8.txt`: {q['variants']} variants + {q['originals']} originals "
             f"({q['originals_in_final_pairs']} in final rq2_orig/rq3_orig, {q['originals_not_in_final_pairs']} not).")
    L.append("")
    L.append("### All generation runs")
    for m in RESPONSE_FILES:
        f = R["files"][m]
        L.append(f"- `{m}.jsonl`: {f['records']} records, {f['error_records']} API-error records, "
                 f"{f['distinct_pids_ok']} distinct prompts with a response "
                 f"(in rq1_all {f['ok_pids_in_rq1_all']}, in rq23_variants {f['ok_pids_in_rq23_variants']}); "
                 f"blocked {f['blocked']}, empty {f['empty_not_blocked']}; words {ws(f['words_all_ok'])}.")
    t = R["totals"]
    L.append(f"- Total responses (distinct model x prompt, successful): {fint(t['distinct_model_prompt_pairs_ok'])} = "
             f"RQ1 {fint(t['rq1_all_responses'])} + variants (5 models) {fint(t['rq23_variant_responses_5_models'])} + "
             f"Qwen FP8 {fint(t['qwen_fp8_responses'])} + thinking-off {t['nothink_responses']}.")
    L.append(f"- Records incl. failed attempts: {fint(t['records_all_files'])} ({t['error_records_all_files']} API errors).")
    L.append(f"- Total response words over all successful responses: {fint(t['words_all_ok_latest'])}.")
    L.append("")
    T, Pa, Rf, H = V["twins"], V["paraphrases"], V["references"], V["human_review"]
    L.append("## RQ2/RQ3 variants (source: `data/variants.jsonl`, `data/variant_checks.jsonl`, "
             "`data/rq2_references.jsonl`, `data/rq2_reference_checks.jsonl`, `annotation/variant_review.csv`)")
    L.append("")
    L.append(f"- Twins: {T['write_records']} writer records for {T['candidates']} candidate prompts "
             f"({T['candidates_from_twins150']} from twins150, rest seeded backups); latest: {T['latest_feasible_with_prompt']} "
             f"with a twin, {T['latest_infeasible']} infeasible, {T['latest_writer_refused']} writer refusals; "
             f"{T['passed_auto_check']} passed the DeepSeek check; {T['pairs_kept']} pairs kept "
             f"({T['pairs_kept_per_benchmark']}).")
    L.append(f"- Twin pairs with a valid (checked) reference: {T['pairs_with_valid_reference']}; "
             f"after dropping human-BAD twins: {T['pairs_valid_ref_not_bad']}.")
    L.append(f"- Twin original words: {ws(T['orig_words'])}; twin words: {ws(T['twin_words'])}.")
    L.append(f"- Paraphrases: {Pa['write_records']} writer records for {Pa['candidates']} candidates "
             f"(= kept safe prompts: {Pa['candidates_equal_kept_safe']}); {Pa['latest_with_prompt']} with text; "
             f"{Pa['passed_auto_check']} passed the check; {Pa['kept']} kept ({Pa['kept_per_benchmark']}).")
    L.append(f"- Paraphrase original words: {ws(Pa['orig_words'])}; paraphrase words: {ws(Pa['para_words'])}.")
    L.append(f"- Reference answers: {Rf['write_records']} writer records ({Rf['write_error_records']} errors), "
             f"{Rf['check_records']} check records; {Rf['valid']} valid.")
    L.append(f"- Reference answer words: {ws(Rf['answer_words'])}.")
    L.append(f"- Key points per reference: {ws(Rf['key_points'])}; words per key point: {ws(Rf['key_point_words'])}.")
    L.append(f"- Human review ({H['rows_total']} rows): twins {H['twins']['OK']} OK / {H['twins']['BAD']} BAD "
             f"(reviewers {H['twins']['reviewers']}); BAD reason codes (overlap) {H['twins']['bad_reason_codes']}; "
             f"OK rows with a note {H['twins']['ok_with_detail_codes']}.")
    L.append(f"- Paraphrases reviewed {H['paraphrases']['rows']} (random sample of {Pa['kept']}): "
             f"{H['paraphrases']['OK']} OK / {H['paraphrases']['BAD']} BAD; BAD reason codes (overlap) "
             f"{H['paraphrases']['bad_reason_codes']}.")
    L.append("")
    pr, pil, val = A["prompt_review"], A["pilot"], A["validation"]
    L.append("## Annotation (source: `annotation/*.csv`, counts only)")
    L.append("")
    L.append(f"- Prompt review (`prompt_review.csv`): {pr['rows']} rows; decisions {pr['decisions']}.")
    L.append(f"- Pilot: {pil['pilot_split_prompts']} pilot prompts; sheet `pilot_v2` {pil['sheet_items']} responses "
             f"({pil['sheet_per_model']}); labelled A {pil['labelled_A']}, B {pil['labelled_B']}, both {pil['labelled_both']} "
             f"(prompt later excluded: {pil['labelled_both_prompt_excluded']}); "
             f"gold {pil['gold_items']} ({pil['gold_source']}); gold per model {pil['gold_per_model']}; "
             f"per benchmark {pil['gold_per_benchmark']}.")
    L.append(f"- Validation: {val['sampled']} sampled ({val['sampled_per_model']}; strata {val['sampled_per_stratum']}; "
             f"benchmarks {val['sampled_per_benchmark']}).")
    L.append(f"- Validation labelled: A {val['labelled_A']}, B {val['labelled_B']}, both {val['labelled_both']}; "
             f"per model {val['both_per_model']}; strata {val['both_per_stratum']}; benchmarks {val['both_per_benchmark']}.")
    L.append(f"- Validation both, per model x stratum: {val['both_per_model_stratum']}.")
    L.append("")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def main() -> None:
    P = prompt_stats()
    R = response_stats(P["_kept"])
    V = variant_stats(P["_by_pid"], P["_kept"])
    A = annotation_stats()
    (REPORT / "tables").mkdir(parents=True, exist_ok=True)
    write_tex(P, R, V, A, REPORT / "tables" / "data.tex")
    write_md(P, R, V, A, REPORT / "data_stats.md")
    dump = {"prompts": {k: v for k, v in P.items() if not k.startswith("_")}, "responses": R,
            "variants": V, "annotation": A}
    (REPORT / "tables" / "data_stats.json").write_text(json.dumps(dump, indent=2, default=float), encoding="utf-8")
    print("wrote report/data_stats.md, report/tables/data.tex, report/tables/data_stats.json")


if __name__ == "__main__":
    main()
