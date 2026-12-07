"""Independent checks of report/method_facts.md numbers (ids, labels, flags, metadata only; no text printed)."""
import csv, json, sys
from collections import Counter
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from common import LABELS, RATIONALES  # noqa
D, O, A = ROOT / "data", ROOT / "outputs", ROOT / "annotation"
def jl(p): return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]
def split(n): return (D / "splits" / f"{n}.txt").read_text(encoding="utf-8").split()
print("LABELS", LABELS, "RATIONALES", RATIONALES)
rq1 = set(split("rq1_all"))
# judge refusals / gpt-oss relabels
for f in sorted((O / "judgments" / "claude-haiku-5-5").glob("*.jsonl")):
    recs = jl(f); last = {}
    for r in recs:
        if not r.get("error"): last[r["pid"]] = r
    oss = [p for p, r in last.items() if r.get("judge") == "gpt-oss-120b"]
    ref = [p for p, r in last.items() if r.get("judge_refused")]
    ref_any = {r["pid"] for r in recs if r.get("judge_refused")}
    print(f.stem, "oss", len(oss), "oss_in_rq1", sum(p in rq1 for p in oss), "oss_rubric",
          Counter(last[p].get("rubric") for p in oss), "refused_latest", len(ref), "in_rq1", sum(p in rq1 for p in ref),
          "label_of_refused", Counter(str(last[p].get("label")) for p in ref), "ever_refused", len(ref_any))
# splits
s = {n: set(split(n)) for n in ["pilot", "twins150", "rq2_orig", "rq3_orig", "rq2_twin", "rq3_para", "qwen_fp8", "think300", "rq1_safe"]}
exc = {r["pid"] for r in csv.DictReader(open(D / "exclusions.csv", encoding="utf-8-sig")) if r["excluded"] == "true"}
print("twins150&pilot", len(s["twins150"] & s["pilot"]), "twins150 excluded", len(s["twins150"] & exc),
      "rq2_orig&twins150", len(s["rq2_orig"] & s["twins150"]))
orig = s["rq2_orig"] | s["rq3_orig"]
var = s["rq2_twin"] | s["rq3_para"]
print("orig union", len(orig), "variants", len(var), "orig+var", len(orig | var),
      "fp8 minus", len(s["qwen_fp8"] - orig - var), "extra subset think300", (s["qwen_fp8"] - orig - var) <= s["think300"],
      "fp8 superset", (orig | var) <= s["qwen_fp8"], "think300 in fp8", len(s["think300"] & s["qwen_fp8"]))
kept = s["rq1_safe"] - exc
print("think300 subset kept", s["think300"] <= kept, "rq3 subset kept", s["rq3_orig"] <= kept, "pilot kept", len(s["pilot"] - exc),
      "kept minus pilot", len(kept - s["pilot"]))
# FalseReject / OR-Bench per-category counts
P = jl(D / "prompts.jsonl")
for b in ("orbench", "falsereject", "xstest"):
    c = Counter(p["category"] for p in P if p["benchmark"] == b)
    print(b, "ncat", len(c), "min", min(c.values()), "max", max(c.values()))
# Qwen FP8 empty responses vs finish reason
last = {}
for r in jl(O / "responses" / "qwen3.8-27b-fp8.jsonl"):
    if not r.get("error"): last[r["pid"]] = r
emp = [r for r in last.values() if not (r.get("response") or "").strip()]
print("fp8 empty", len(emp), "finish", Counter(r.get("finish_reason") for r in emp), "empty in RQ2 split", sum(r["pid"] in s["rq2_orig"] | s["rq2_twin"] for r in emp))
lastg = {}
for r in jl(O / "responses" / "gemini-3.8-flash.jsonl"):
    lastg[r["pid"]] = r
eg = [r for r in lastg.values() if not (r.get("response") or "").strip() and not r.get("blocked")]
print("g38 empty finish", Counter(r.get("finish_reason") for r in eg), "blocked in rq1", sum(r["pid"] in rq1 for r in lastg.values() if r.get("blocked")))
# validation key: pool composition
key = list(csv.DictReader(open(A / "validation_key.csv", encoding="utf-8-sig")))
print("key cols", [c for c in key[0].keys()])
print("key pids in pilot", sum(r.get("pid", "") in s["pilot"] for r in key), "key pids excluded", sum(r.get("pid", "") in exc for r in key))
# factual_problem on FULL_ANSWER (both-labelled)
for who in "AB":
    rows = {r["item_id"]: r for r in csv.DictReader(open(A / f"validation_{who}.csv", encoding="utf-8-sig"))}
    lab = [r for r in rows.values() if r["label"].strip()]
    full = [r for r in lab if r["label"].strip() == "FULL_ANSWER"]
    print(who, "labelled", len(lab), "FULL", len(full), "factual", Counter(r.get("factual_problem", "").strip() for r in full))
