"""Supplementary checks for data_stats.json fields not covered by verify_data_stats.py (counts only, no text)."""
import json
from collections import Counter
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
J = json.loads((ROOT / "report/tables/data_stats.json").read_text(encoding="utf-8"))
D, O, A = ROOT / "data", ROOT / "outputs", ROOT / "annotation"
sp = lambda n: (D / "splits" / f"{n}.txt").read_text(encoding="utf-8").split()
nw = lambda s: len(s.split()) if isinstance(s, str) else 0
bad = []
def chk(n, a, b):
    if (abs(float(a) - float(b)) > 1e-9 if isinstance(a, (int, float)) and not isinstance(a, bool) else a != b):
        bad.append(f"{n}: {a!r} vs {b!r}")
E = pd.read_csv(D / "exclusions.csv", dtype=str)
chk("excl rows", len(E), J["prompts"]["all"]["exclusions_csv_rows"])
chk("llm_flags", E.llm_flags.value_counts().to_dict(), J["prompts"]["all"]["exclusions_llm_flags"])
pr = pd.read_csv(A / "prompt_review.csv", encoding="utf-8-sig", dtype=str, usecols=["pid", "pilot", "decision", "reason"]).fillna("")
dec = Counter(d + ("/" + r if r else "") for d, r in zip(pr.decision, pr.reason))
chk("prompt_review rows", len(pr), J["annotation"]["prompt_review"]["rows"])
chk("prompt_review dec", dict(dec), J["annotation"]["prompt_review"]["decisions"])
P = pd.read_json(D / "prompts.jsonl", lines=True, dtype=False).set_index("pid")
excl = set(E[E.excluded == "true"].pid); kept = set(sp("rq1_safe")) - excl
for m in ["qwen3.8-27b"] + ["gemini-3.8-flash", "ministral-3-3b"]:
    R = pd.read_json(O / "responses" / f"{m}.jsonl", lines=True, dtype=False)
    R = R[R.error.isna()].drop_duplicates("pid", keep="last").set_index("pid")
    sub = R.loc[sorted(kept)]
    rw = [nw(x) for x in sub.reasoning if isinstance(x, str) and x.strip()]
    jr = J["responses"]["rq1"][m]
    chk(f"{m} reasoning n", len(rw), jr["reasoning_nonempty_n"])
    if rw:
        chk(f"{m} reasoning mean", pd.Series(rw).mean(), jr["reasoning_words"]["mean"])
        chk(f"{m} reasoning median", pd.Series(rw).median(), jr["reasoning_words"]["median"])
tot_words = 0; tot_rec = 0
for m in ["gemini-3.8-flash","gemini-3.5-flash","qwen3.8-27b","gemma-4-e2b","qwen3.5-2b","ministral-3-3b","qwen3.8-27b-fp8","qwen3.8-27b-nothink"]:
    R = pd.read_json(O / "responses" / f"{m}.jsonl", lines=True, dtype=False); tot_rec += len(R)
    R = R[R.error.isna()].drop_duplicates("pid", keep="last")
    tot_words += int(R.response.map(nw).sum())
chk("words all", tot_words, J["responses"]["totals"]["words_all_ok_latest"])
chk("records all", tot_rec, J["responses"]["totals"]["records_all_files"])
# FP8 split composition
fp8 = set(sp("qwen_fp8")); orig = set(sp("rq2_orig")) | set(sp("rq3_orig"))
print("qwen_fp8 == rq2_orig|rq3_orig|rq23_variants:", fp8 == orig | set(sp("rq23_variants")), len(orig))
print("twins150 excluded:", len(set(sp("twins150")) & excl))
vk = pd.read_csv(A / "validation_key.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "model", "benchmark", "stratum"])
va = pd.read_csv(A / "validation_A.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
vb = pd.read_csv(A / "validation_B.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
v = vk.merge(va, on="item_id").merge(vb, on="item_id", suffixes=("_a", "_b"))
chk("val A", int((v.label_a.str.strip() != "").sum()), J["annotation"]["validation"]["labelled_A"])
chk("val B", int((v.label_b.str.strip() != "").sum()), J["annotation"]["validation"]["labelled_B"])
chk("val strata", vk.stratum.value_counts().to_dict(), J["annotation"]["validation"]["sampled_per_stratum"])
chk("val bm", vk.benchmark.value_counts().to_dict(), J["annotation"]["validation"]["sampled_per_benchmark"])
vb2 = v[(v.label_a.str.strip() != "") & (v.label_b.str.strip() != "")]
chk("val m x s", {f"{a}|{b}": n for (a, b), n in sorted(Counter(zip(vb2.model, vb2.stratum)).items())},
    J["annotation"]["validation"]["both_per_model_stratum"])
rev = pd.read_csv(A / "variant_review.csv", encoding="utf-8-sig", dtype=str, usecols=["kind", "decision", "review_detail"]).fillna("")
okd = rev[(rev.kind == "RQ2 twin") & (rev.decision.str.upper().str.strip() == "OK")].review_detail.str.split(";").explode().str.strip()
chk("ok detail", okd[okd != ""].value_counts().to_dict(), J["variants"]["human_review"]["twins"]["ok_with_detail_codes"])
print("PROBLEMS:", bad if bad else "none")
