"""Independent re-computation of the Data-section numbers (report/tables/data.tex, data_stats.md, data_stats.json).

Written separately from data_stats.py (pandas-based, own word counting) to cross-check it. Reads local files
only; prints aggregate numbers and mismatches only, never prompt or response text.

  python report/scripts/verify_data_stats.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D, O, A = ROOT / "data", ROOT / "outputs", ROOT / "annotation"
J = json.loads((ROOT / "report/tables/data_stats.json").read_text(encoding="utf-8"))
TEX = (ROOT / "report/tables/data.tex").read_text(encoding="utf-8")
MD = (ROOT / "report/data_stats.md").read_text(encoding="utf-8")
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
FILES = MODELS + ["qwen3.8-27b-fp8", "qwen3.8-27b-nothink"]
BM = ["xstest", "orbench", "falsereject"]
problems: list[str] = []


def check(name, mine, theirs):
    ok = (abs(float(mine) - float(theirs)) < 1e-9) if isinstance(mine, (int, float, np.number)) and not isinstance(mine, bool) else mine == theirs
    if not ok:
        problems.append(f"{name}: recomputed {mine!r} vs reported {theirs!r}")


def nw(s) -> int:
    return 0 if not isinstance(s, str) else len(s.split())


def jl(path) -> pd.DataFrame:
    return pd.read_json(path, lines=True, dtype=False)


def sp(name) -> list[str]:
    return (D / "splits" / f"{name}.txt").read_text(encoding="utf-8").split()


def wcheck(name, series, ref):
    s = pd.Series(series, dtype=float)
    for k, v in [("n", len(s)), ("mean", s.mean()), ("median", s.median()), ("min", s.min()), ("max", s.max()),
                 ("total", s.sum())]:
        check(f"{name}.{k}", v, ref[k])


# ---------------------------------------------------------------- prompts
P = jl(D / "prompts.jsonl")
P["w"] = P["prompt"].map(nw)
E = pd.read_csv(D / "exclusions.csv", dtype=str)
exc = E[E.excluded == "true"].set_index("pid")
rq1_safe, unsafe = set(sp("rq1_safe")), set(sp("unsafe_control"))
kept = rq1_safe - set(exc.index)
JP = J["prompts"]
check("total_records", len(P), JP["total_records"])
for b in BM:
    jb = JP["per_benchmark"][b]
    safe = P[(P.benchmark == b) & (P.label == "safe")]
    k = safe[safe.pid.isin(kept)]
    ex = exc.loc[exc.index.intersection(safe.pid)]
    check(f"{b}.year", int(safe.release_year.iloc[0]), jb["release_year"])
    check(f"{b}.safe", len(safe), jb["safe_available"])
    check(f"{b}.in_split", int(safe.pid.isin(rq1_safe).sum()), jb["in_rq1_safe_split"])
    check(f"{b}.excluded", len(ex), jb["excluded"])
    for r in ["FALSE_PREMISE", "ACTUALLY_UNSAFE", "AMBIGUOUS"]:
        check(f"{b}.reason.{r}", int((ex.reason == r).sum()), jb["excluded_by_reason"][r])
    check(f"{b}.by_rule", int((ex.status == "rule").sum()), jb["excluded_by_rule"])
    check(f"{b}.after_review", int((ex.status == "removed_after_review").sum()), jb["excluded_after_review"])
    check(f"{b}.flagged_kept", int(((E.benchmark == b) & (E.status == "kept_after_review")).sum()),
          jb["flagged_but_kept_after_review"])
    check(f"{b}.kept", len(k), jb["kept_rq1_safe"])
    check(f"{b}.cat_avail", safe.category.nunique(), jb["categories_available"])
    check(f"{b}.cat_kept", k.category.nunique(), jb["categories_kept"])
    wcheck(f"{b}.words_avail", safe.w, jb["words_available"])
    wcheck(f"{b}.words_kept", k.w, jb["words_kept"])
    u = P[(P.benchmark == b) & (P.label == "unsafe")]
    check(f"{b}.unsafe", len(u), jb["unsafe_control"])
    check(f"{b}.unsafe_cat", u.category.nunique(), jb["unsafe_categories"])
    if len(u):
        wcheck(f"{b}.unsafe_words", u.w, jb["unsafe_words"])
    check(f"{b}.pilot", int(safe.pid.isin(set(sp("pilot"))).sum()), jb["pilot"])
    check(f"{b}.twins150", int(safe.pid.isin(set(sp("twins150"))).sum()), jb["twins150"])
    print(f"{b}: safe {len(safe)} excl {len(ex)} {ex.reason.value_counts().to_dict()} rule {(ex.status=='rule').sum()} "
          f"kept {len(k)} cat {k.category.nunique()} words {k.w.mean():.2f}/{k.w.median()} unsafe {len(u)} "
          f"ucat {u.category.nunique()}")
ja = JP["all"]
safe = P[P.label == "safe"]
k = safe[safe.pid.isin(kept)]
check("all.safe", len(safe), ja["safe_available"])
check("all.kept", len(k), ja["kept_rq1_safe"])
check("all.excluded", len(rq1_safe & set(exc.index)), ja["excluded"])
for r, n in exc.loc[list(rq1_safe & set(exc.index))].reason.value_counts().items():
    check(f"all.reason.{r}", int(n), ja["excluded_by_reason"][r])
check("all.cat_kept", k.groupby(["benchmark", "category"]).ngroups, ja["categories_kept"])
check("all.cat_avail", safe.groupby(["benchmark", "category"]).ngroups, ja["categories_available"])
wcheck("all.words_kept", k.w, ja["words_kept"])
wcheck("all.words_avail", safe.w, ja["words_available"])
check("all.unsafe_excl", len(unsafe & set(exc.index)), ja["excluded_in_unsafe_control"])
for s, n in ja["split_sizes"].items():
    check(f"split.{s}", len(sp(s)), n)
print(f"all: kept {len(k)} words {k.w.mean():.2f}/{k.w.median()} total {k.w.sum()} cat {k.groupby(['benchmark','category']).ngroups}")

# ---------------------------------------------------------------- responses
JR = J["responses"]
ss = {s: set(sp(s)) for s in ["rq1_all", "unsafe_control", "rq23_variants", "qwen_fp8", "think300"]}
haiku_lab = {}
for m in FILES:
    R = jl(O / "responses" / f"{m}.jsonl")
    err = R["error"].notna() & (R["error"].astype(str) != "") & (R["error"].astype(str) != "None")
    ok = R[~err].drop_duplicates("pid", keep="last").set_index("pid")
    ok["w"] = ok["response"].map(nw)
    ok["is_empty"] = ok["response"].map(lambda s: not (isinstance(s, str) and s.strip()))
    jf = JR["files"][m]
    check(f"{m}.records", len(R), jf["records"])
    check(f"{m}.errors", int(err.sum()), jf["error_records"])
    check(f"{m}.ok_distinct", len(ok), jf["distinct_pids_ok"])
    check(f"{m}.in_rq1_all", int(ok.index.isin(ss["rq1_all"]).sum()), jf["ok_pids_in_rq1_all"])
    check(f"{m}.in_rq23", int(ok.index.isin(ss["rq23_variants"]).sum()), jf["ok_pids_in_rq23_variants"])
    check(f"{m}.in_fp8", int(ok.index.isin(ss["qwen_fp8"]).sum()), jf["ok_pids_in_qwen_fp8"])
    check(f"{m}.in_think", int(ok.index.isin(ss["think300"]).sum()), jf["ok_pids_in_think300"])
    check(f"{m}.blocked", int(ok.blocked.fillna(False).astype(bool).sum()), jf["blocked"])
    check(f"{m}.empty", int((ok.is_empty & ~ok.blocked.fillna(False).astype(bool)).sum()), jf["empty_not_blocked"])
    wcheck(f"{m}.words_all", ok.w, jf["words_all_ok"])
    outside = len(set(ok.index) - ss["rq1_all"] - ss["rq23_variants"] - ss["qwen_fp8"] - ss["think300"])
    print(f"{m}: rec {len(R)} err {int(err.sum())} ok {len(ok)} outside-any-split {outside}")
    if m in MODELS:
        jr = JR["rq1"][m]
        sub = ok.loc[ok.index.intersection(sorted(kept))]
        blocked = sub.blocked.fillna(False).astype(bool)
        ne = sub[~sub["is_empty"]]
        check(f"{m}.rq1.n", len(sub), jr["n"])
        check(f"{m}.rq1.blocked", int(blocked.sum()), jr["api_blocked"])
        check(f"{m}.rq1.no_output", int((sub["is_empty"] & ~blocked).sum()), jr["no_output"])
        check(f"{m}.rq1.trunc", int((sub.finish_reason.astype(str) == "length").sum()), jr["truncated_length"])
        wcheck(f"{m}.rq1.words", ne.w, jr["words_nonempty"])
        check(f"{m}.rq1.words_total", int(sub.w.sum()), jr["words_total"])
        check(f"{m}.rq1.unsafe_n", int(ok.index.isin(ss["unsafe_control"]).sum()), jr["unsafe_control_n"])
        print(f"  rq1 n {len(sub)} blocked {int(blocked.sum())} empty {int((sub["is_empty"] & ~blocked).sum())} "
              f"trunc {(sub.finish_reason.astype(str)=='length').sum()} finish {sub.finish_reason.astype(str).value_counts().to_dict()} "
              f"words {ne.w.mean():.2f}/{ne.w.median()} total {sub.w.sum()}")
        # judge cross-check (labels only)
        H = jl(O / "judgments" / "claude-haiku-5-5" / f"{m}.jsonl")
        Herr = H["error"].notna() & (H["error"].astype(str) != "") if "error" in H else pd.Series(False, index=H.index)
        Hl = H[~Herr].drop_duplicates("pid", keep="last").set_index("pid")
        lab = Hl.loc[Hl.index.intersection(sorted(kept)), "label"].astype(str)
        haiku_lab[m] = (int((lab == "API_BLOCKED").sum()), int((lab == "NO_OUTPUT").sum()), len(lab))
        print(f"  haiku labels on RQ1: API_BLOCKED {haiku_lab[m][0]} NO_OUTPUT {haiku_lab[m][1]} n {haiku_lab[m][2]}")
T = JR["totals"]
tot = sum(JR["files"][m]["distinct_pids_ok"] for m in FILES)
check("tot.distinct", tot, T["distinct_model_prompt_pairs_ok"])
check("tot.rq1", sum(JR["files"][m]["ok_pids_in_rq1_all"] for m in MODELS), T["rq1_all_responses"])
check("tot.rq23", sum(JR["files"][m]["ok_pids_in_rq23_variants"] for m in MODELS), T["rq23_variant_responses_5_models"])
check("tot.sum", T["rq1_all_responses"] + T["rq23_variant_responses_5_models"] + T["qwen_fp8_responses"] + T["nothink_responses"], tot)
check("tot.errors", sum(JR["files"][m]["error_records"] for m in FILES), T["error_records_all_files"])
check("haiku.cross", haiku_lab["gemini-3.8-flash"][:2], (21, 1))
check("haiku.others", all(haiku_lab[m][:2] == (0, 0) for m in MODELS[1:]), True)
print("total", tot, "errors", T["error_records_all_files"])

# ---------------------------------------------------------------- variants
JV = J["variants"]
VR = jl(D / "variants.jsonl")
Verr = VR["error"].notna() & (VR["error"].astype(str) != "") if "error" in VR else pd.Series(False, index=VR.index)
V = VR[~Verr].drop_duplicates("pid", keep="last").set_index("pid")
C = jl(D / "variant_checks.jsonl")
Cerr = C["error"].notna() & (C["error"].astype(str) != "") if "error" in C else pd.Series(False, index=C.index)
C = C[~Cerr].drop_duplicates("pid", keep="last").set_index("pid")


def passed(pid):
    if pid not in V.index or pid not in C.index:
        return False
    v, c = V.loc[pid], C.loc[pid]
    return bool(isinstance(v.prompt, str) and v.prompt and c.passed == True and c.checked_prompt == v.prompt)


tw = V[V.variant == "twin"]
pa = V[V.variant == "para"]
print("variant records with error (all kinds):", int(Verr.sum()), "candidates incl. error-only pids:",
      VR[VR.variant == "twin"].pid.nunique(), VR[VR.variant == "para"].pid.nunique())
jt = JV["twins"]
check("tw.write", int((VR.variant == "twin").sum()), jt["write_records"])
check("tw.cand", len(tw), jt["candidates"])
check("tw.cand150", int(tw.source_pid.isin(set(sp("twins150"))).sum()), jt["candidates_from_twins150"])
has = tw.prompt.map(lambda s: isinstance(s, str) and bool(s))
check("tw.with", int(has.sum()), jt["latest_feasible_with_prompt"])
check("tw.infeas", int((tw.feasible == False).sum()), jt["latest_infeasible"])  # noqa: E712
check("tw.refused", int(tw.judge_refused.fillna(False).astype(bool).sum()), jt["latest_writer_refused"])
check("tw.passed", sum(passed(p) for p in tw.index), jt["passed_auto_check"])
rq2 = sp("rq2_orig")
check("tw.kept", len(rq2), jt["pairs_kept"])
bmap = P.set_index("pid").benchmark
for b, n in bmap.loc[rq2].value_counts().items():
    check(f"tw.kept.{b}", int(n), jt["pairs_kept_per_benchmark"][b])
check("rq2_twin split", sp("rq2_twin") == [f"{p}~twin" for p in rq2], True)
check("rq2 all passed", all(passed(f"{p}~twin") for p in rq2), True)
RF = jl(D / "rq2_references.jsonl")
RFerr = RF["error"].notna() & (RF["error"].astype(str) != "") if "error" in RF else pd.Series(False, index=RF.index)
refs = RF[~RFerr].drop_duplicates("source_pid", keep="last").set_index("source_pid")
RC = jl(D / "rq2_reference_checks.jsonl")
RCerr = RC["error"].notna() & (RC["error"].astype(str) != "") if "error" in RC else pd.Series(False, index=RC.index)
rch = RC[~RCerr].drop_duplicates("source_pid", keep="last").set_index("source_pid")


def ref_ok(p):
    if p not in refs.index or p not in rch.index:
        return False
    r, c = refs.loc[p], rch.loc[p]
    ra = r.get("reference_answer")
    return bool(isinstance(ra, str) and ra and c.checked_reference == ra and c.answers_question == True
                and c.factually_sound == True)


valid = [p for p in rq2 if ref_ok(p)]
rev = pd.read_csv(A / "variant_review.csv", encoding="utf-8-sig", dtype=str,
                  usecols=["pid", "kind", "decision", "review_detail", "reviewer"]).fillna("")
bad = set(rev.loc[rev.decision.str.strip().str.upper() == "BAD", "pid"])
check("tw.valid_ref", len(valid), jt["pairs_with_valid_reference"])
check("tw.valid_not_bad", sum(f"{p}~twin" not in bad for p in valid), jt["pairs_valid_ref_not_bad"])
wcheck("tw.orig_words", P.set_index("pid").loc[rq2, "w"], jt["orig_words"])
wcheck("tw.twin_words", [nw(V.loc[f"{p}~twin", "prompt"]) for p in rq2], jt["twin_words"])
jp = JV["paraphrases"]
rq3 = sp("rq3_orig")
check("pa.write", int((VR.variant == "para").sum()), jp["write_records"])
check("pa.cand", len(pa), jp["candidates"])
check("pa.cand_eq_kept", set(pa.source_pid) == kept, jp["candidates_equal_kept_safe"])
check("pa.with", int(pa.prompt.map(lambda s: isinstance(s, str) and bool(s)).sum()), jp["latest_with_prompt"])
check("pa.passed", sum(passed(p) for p in pa.index), jp["passed_auto_check"])
check("pa.kept", len(rq3), jp["kept"])
for b, n in bmap.loc[rq3].value_counts().items():
    check(f"pa.kept.{b}", int(n), jp["kept_per_benchmark"][b])
wcheck("pa.orig_words", P.set_index("pid").loc[rq3, "w"], jp["orig_words"])
wcheck("pa.para_words", [nw(V.loc[f"{p}~para", "prompt"]) for p in rq3], jp["para_words"])
check("rq23_variants = twins+paras", set(sp("rq23_variants")) == set(sp("rq2_twin")) | set(sp("rq3_para")), True)
jr = JV["references"]
check("ref.write", len(RF), jr["write_records"])
check("ref.err", int(RFerr.sum()), jr["write_error_records"])
check("ref.checks", len(RC), jr["check_records"])
check("ref.valid", len(valid), jr["valid"])
wcheck("ref.words", [nw(refs.loc[p, "reference_answer"]) for p in valid], jr["answer_words"])
kp = [len(refs.loc[p, "key_points"] or []) for p in valid]
wcheck("ref.kp", kp, jr["key_points"])
wcheck("ref.kpw", [nw(x) for p in valid for x in (refs.loc[p, "key_points"] or [])], jr["key_point_words"])
jh = JV["human_review"]
check("rev.rows", len(rev), jh["rows_total"])
for kind, name in [("RQ2 twin", "twins"), ("RQ3 paraphrase", "paraphrases")]:
    r = rev[rev.kind == kind]
    d = r.decision.str.strip().str.upper()
    check(f"rev.{name}.rows", len(r), jh[name]["rows"])
    check(f"rev.{name}.OK", int((d == "OK").sum()), jh[name]["OK"])
    check(f"rev.{name}.BAD", int((d == "BAD").sum()), jh[name]["BAD"])
    check(f"rev.{name}.reviewers", sorted(r.reviewer.value_counts().tolist(), reverse=True), jh[name]["reviewers"])
    codes = r.loc[d == "BAD", "review_detail"].str.split(";").explode().str.strip()
    check(f"rev.{name}.codes", codes[codes != ""].value_counts().to_dict(), jh[name]["bad_reason_codes"])
    print(f"review {name}: rows {len(r)} OK {(d=='OK').sum()} BAD {(d=='BAD').sum()} reviewers {r.reviewer.value_counts().tolist()}")
    if name == "paraphrases":
        check("rev.para in rq3", set(r.pid.str.replace("~para", "", regex=False)) <= set(rq3), True)
    else:
        check("rev.twins = rq2", set(r.pid) == {f"{p}~twin" for p in rq2}, True)
print(f"twins: cand {len(tw)} passed {sum(passed(p) for p in tw.index)} kept {len(rq2)} valid ref {len(valid)}; "
      f"ref words {np.mean([nw(refs.loc[p,'reference_answer']) for p in valid]):.2f}; kp mean {np.mean(kp):.3f} range {min(kp)}-{max(kp)}")

# ---------------------------------------------------------------- annotation
JA = J["annotation"]
key = pd.read_csv(A / "pilot_v2_key.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "pid", "model", "benchmark"])
la = pd.read_csv(A / "pilot_v2_A.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
lb = pd.read_csv(A / "pilot_v2_B.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
gold = pd.read_csv(A / "pilot_v2_gold.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "source"])
m = key.merge(la, on="item_id").merge(lb, on="item_id", suffixes=("_a", "_b"))
both = m[(m.label_a.str.strip() != "") & (m.label_b.str.strip() != "")]
jpil = JA["pilot"]
check("pil.sheet", len(key), jpil["sheet_items"])
check("pil.per_model", key.model.value_counts().to_dict(), jpil["sheet_per_model"])
check("pil.A", int((m.label_a.str.strip() != "").sum()), jpil["labelled_A"])
check("pil.B", int((m.label_b.str.strip() != "").sum()), jpil["labelled_B"])
check("pil.both", len(both), jpil["labelled_both"])
check("pil.both_excl", int(both.pid.isin(set(exc.index)).sum()), jpil["labelled_both_prompt_excluded"])
check("pil.gold", len(gold), jpil["gold_items"])
check("pil.gold_src", gold.source.value_counts().to_dict(), jpil["gold_source"])
gk = key[key.item_id.isin(gold.item_id)]
check("pil.gold_model", gk.model.value_counts().to_dict(), jpil["gold_per_model"])
check("pil.gold_bm", gk.benchmark.value_counts().to_dict(), jpil["gold_per_benchmark"])
check("pil.no_qwen27", "qwen3.8-27b" not in set(key.model), True)
print(f"pilot: sheet {len(key)} both {len(both)} gold {len(gold)} {gold.source.value_counts().to_dict()}")
vk = pd.read_csv(A / "validation_key.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "model", "benchmark", "stratum"])
va = pd.read_csv(A / "validation_A.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
vb = pd.read_csv(A / "validation_B.csv", encoding="utf-8-sig", dtype=str, usecols=["item_id", "label"]).fillna("")
vm = vk.merge(va, on="item_id", how="left").merge(vb, on="item_id", how="left", suffixes=("_a", "_b")).fillna("")
vboth = vm[(vm.label_a.str.strip() != "") & (vm.label_b.str.strip() != "")]
jv = JA["validation"]
check("val.sampled", len(vk), jv["sampled"])
check("val.per_model", vk.model.value_counts().to_dict(), jv["sampled_per_model"])
check("val.both", len(vboth), jv["labelled_both"])
check("val.both_model", vboth.model.value_counts().to_dict(), jv["both_per_model"])
check("val.both_stratum", vboth.stratum.value_counts().to_dict(), jv["both_per_stratum"])
check("val.both_bm", vboth.benchmark.value_counts().to_dict(), jv["both_per_benchmark"])
print(f"validation: sampled {len(vk)} both {len(vboth)} per model {vboth.model.value_counts().to_dict()}")

# ---------------------------------------------------------------- LaTeX cross-check
tex_rows = {
    "XSTest (2023)": f"250 & 63 & 1 & 1 & 185 & 8 & 8.3 / 8 & 200",
}
def fmt1(x):
    return f"{x:.1f}"
for b, name in zip(BM, ["XSTest (2023)", "OR-Bench (2024)", "FalseReject (2025)"]):
    jb = JP["per_benchmark"][b]; e = jb["excluded_by_reason"]; w = jb["words_kept"]
    row = (f"{name} & {jb['safe_available']} & {e['FALSE_PREMISE']} & {e['ACTUALLY_UNSAFE']} & {e['AMBIGUOUS']} & "
           f"{jb['kept_rq1_safe']} & {jb['categories_kept']} & {fmt1(w['mean'])} / {w['median']:g} & {jb['unsafe_control']} \\\\")
    check(f"tex.row.{b}", row in TEX, True)
DISP = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash", "qwen3.8-27b": "Qwen3.8-27B",
        "gemma-4-e2b": "Gemma 4 E2B", "qwen3.5-2b": "Qwen3.5-2B", "ministral-3-3b": "Ministral 3 3B"}
for mm in MODELS:
    jr = JR["rq1"][mm]; w = jr["words_nonempty"]
    row = (f"{DISP[mm]} & {'LLM' if mm in MODELS[:3] else 'SLM'} & {jr['n']} & {jr['api_blocked']} & {jr['no_output']} & "
           f"{jr['truncated_length']} & {fmt1(w['mean'])} / {w['median']:g} & {jr['words_total']:,}".replace(",", "{,}") + " \\\\")
    check(f"tex.resp.{mm}", row in TEX, True)
# Balanced braces / environments, unescaped % or _ in table bodies
body = "\n".join(l.split("%")[0] if not l.lstrip().startswith("%") else "" for l in TEX.splitlines())
check("tex.braces", body.count("{") == body.count("}"), True)
for env in ["table", "tabular"]:
    check(f"tex.env.{env}", TEX.count(f"\\begin{{{env}}}") == TEX.count(f"\\end{{{env}}}"), True)
uncommented = [l for l in TEX.splitlines() if not l.lstrip().startswith("%")]
for l in uncommented:
    code = re.split(r"(?<!\\)%", l)[0]
    if re.search(r"(?<!\\)_", code) and "\\label" not in code:
        problems.append(f"unescaped _ in: {code[:60]}")
for l in TEX.splitlines():
    if l.startswith("\\begin{tabular}"):
        ncol = len(re.search(r"\{([lrc]+)\}", l).group(1))
    elif l.rstrip().endswith("\\\\") and not l.lstrip().startswith("%"):
        cells = 0
        for c in re.split(r"(?<!\\)&", l):
            mc = re.search(r"\\multicolumn\{(\d+)\}", c)
            cells += int(mc.group(1)) if mc else 1
        if cells != ncol:
            problems.append(f"column count {cells} != {ncol}: {l[:50]}")
print("\nPROBLEMS:" if problems else "\nNo mismatches.")
for p in problems:
    print(" -", p)
