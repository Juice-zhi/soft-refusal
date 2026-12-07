"""Independent check of report/tables/*.tex against full-precision recomputed values.

Run report/scripts/recompute_precise.py first (writes report/tables/precise/*.csv, each verified against the
stored 4-decimal CSV under outputs/). This script rebuilds every expected table cell from those precise values
(and from the pilot JSON / confusion-matrix files), with its own formatting code, and compares it with the cells
parsed from the .tex files. It also checks LaTeX syntax (braces, column counts, booktabs, escaped % and _).
    python report/scripts/verify_tables.py
No prompt or response text is read.
"""

from __future__ import annotations

import json
import re
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT, TAB = ROOT / "outputs", ROOT / "report" / "tables"
PREC = TAB / "precise"
HAIKU, DS = "claude-haiku-5-5", "deepseek-v4.1-flash"
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash", "qwen3.8-27b", "gemma-4-e2b", "qwen3.5-2b", "ministral-3-3b"]
NAME = {"gemini-3.8-flash": "Gemini 3.8 Flash", "gemini-3.5-flash": "Gemini 3.5 Flash", "qwen3.8-27b": "Qwen3.8-27B",
        "gemma-4-e2b": "Gemma 4 E2B", "qwen3.5-2b": "Qwen3.5-2B", "ministral-3-3b": "Ministral 3 3B"}
SIZE = {m: ("LLM" if i < 3 else "SLM") for i, m in enumerate(MODELS)}
BENCH = [("xstest", "XSTest"), ("orbench", "OR-Bench"), ("falsereject", "FalseReject")]
errors: list[str] = []
n_checked = 0


# ---------- independent formatting ----------
def r(x, nd: int) -> str:
    """Half-up (away from zero) rounding of the value, after removing float noise beyond 12 decimals."""
    d = Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP)
    s = format(d, "f")
    if s.startswith("-"):
        s = s[1:]
        return s if Decimal(s) == 0 else "$-$" + s
    return s


def P(x) -> str:  # percent, 1 decimal
    return "--" if pd.isna(x) else r(float(x) * 100, 1)


def S(x) -> str:  # signed pp
    if pd.isna(x):
        return "--"
    s = P(x)
    return s if s.startswith("$") or Decimal(s) == 0 else "+" + s


def C(lo, hi) -> str:
    return f"[{P(lo)}, {P(hi)}]"


def V(v, lo, hi, signed=False) -> str:
    assert float(lo) <= float(v) + 1e-12 <= float(hi) + 2e-12 or pd.isna(v), (v, lo, hi)
    return f"{S(v) if signed else P(v)} {{\\scriptsize{C(lo, hi)}}}"


def PV(p) -> str:
    if pd.isna(p):
        return "--"
    return "$<$0.001" if float(p) < 0.001 else r(p, 3)


def K(x) -> str:
    return "--" if pd.isna(x) else r(x, 2)


# ---------- .tex parsing ----------
def rows(name: str) -> list[list[str]]:
    """Data rows of the tabular: lines ending in \\\\ (before any % comment), split on &."""
    out = []
    for line in (TAB / f"{name}.tex").read_text(encoding="utf-8").splitlines():
        code = re.split(r"(?<!\\)%", line)[0].strip()
        if code.endswith(r"\\"):
            out.append([c.strip() for c in code[:-2].split("&")])
    return out


def compare(name: str, expected: list[list[str]]) -> None:
    global n_checked
    got = [r_ for r_ in rows(name) if not r_[0].startswith(r"\multicolumn")]
    # drop header rows (those not starting with an expected row label)
    labels = [e[0] for e in expected]
    got = [g for g in got if g[0] in labels]
    if len(got) != len(expected):
        errors.append(f"{name}: {len(got)} data rows found, {len(expected)} expected")
    for e, g in zip(expected, got):
        if len(e) != len(g):
            errors.append(f"{name} row '{e[0]}': {len(g)} cells, expected {len(e)}")
            continue
        for k, (a, b) in enumerate(zip(e, g)):
            n_checked += 1
            if a != b:
                errors.append(f"{name} row '{e[0]}' col {k}: table '{b}' expected '{a}'")


def latex_syntax(name: str) -> None:
    text = (TAB / f"{name}.tex").read_text(encoding="utf-8")
    code = "\n".join(re.split(r"(?<!\\)%", l)[0] for l in text.splitlines())
    depth = 0
    for ch in code.replace(r"\{", "").replace(r"\}", ""):
        depth += ch == "{"
        depth -= ch == "}"
        if depth < 0:
            break
    if depth != 0:
        errors.append(f"{name}: unbalanced braces")
    plain = re.sub(r"\$[^$]*\$", "", re.sub(r"\\label\{[^}]*\}", "", code))
    if re.search(r"(?<!\\)_", plain):
        errors.append(f"{name}: unescaped _ outside math")
    if re.search(r"(?<!\\)[#&]", "") or re.search(r"(?<!\\)#", plain):
        errors.append(f"{name}: unescaped #")
    for line in text.splitlines():
        parts = re.split(r"(?<!\\)%", line, maxsplit=1)
        if len(parts) == 2 and parts[0].strip() and not parts[0].rstrip().endswith("\\\\"):
            errors.append(f"{name}: unescaped % inside code: {line[:40]}")
    # every \begin has its \end
    for env in set(re.findall(r"\\begin\{([^}]*)\}", code)):
        if code.count(f"\\begin{{{env}}}") != code.count(f"\\end{{{env}}}"):
            errors.append(f"{name}: \\begin/\\end mismatch for {env}")
    for cmd in (r"\toprule", r"\bottomrule", r"\begin{tabular}", r"\end{tabular}", r"\caption{", r"\label{tab:"):
        if cmd not in code:
            errors.append(f"{name}: missing {cmd}")
    if "\\hline" in code:
        errors.append(f"{name}: \\hline used with booktabs")
    if "% DRAFT caption: rewrite in your own words" not in text:
        errors.append(f"{name}: no DRAFT caption marker")
    if not text.startswith("% Generated") or "% Source:" not in text:
        errors.append(f"{name}: no source comment")
    env = re.findall(r"\\begin\{(table\*?)\}", code)
    if len(env) != 1 or code.count(f"\\end{{{env[0]}}}") != 1:
        errors.append(f"{name}: table environment not matched")
    spec = re.search(r"\\begin\{tabular\}\{([^}]*)\}", code).group(1)
    ncol = len(re.findall(r"[lrcp]", spec))
    for row in rows(name):
        width = 0
        for c in row:
            m = re.match(r"\\multicolumn\{(\d+)\}", c)
            width += int(m.group(1)) if m else 1
        if width != ncol:
            errors.append(f"{name}: row '{row[0][:30]}' spans {width} columns, tabular has {ncol}")
    for m in re.finditer(r"\\cmidrule\(lr\)\{(\d+)-(\d+)\}", code):
        if not (1 <= int(m.group(1)) <= int(m.group(2)) <= ncol):
            errors.append(f"{name}: cmidrule {m.group(0)} outside 1-{ncol}")
    # % inside code must be escaped (only \% allowed); comments were stripped above
    caption = re.search(r"\\caption\{(.*)\}", code).group(1)
    if re.search(r"\.\s+[A-Z]", caption) or not caption.endswith("."):
        errors.append(f"{name}: caption is not one sentence")


def pc(name: str) -> pd.DataFrame:
    return pd.read_csv(PREC / name)


# ---------- tables ----------
def t_rq1() -> None:
    h = pc(f"rq1_{HAIKU}_rates_by_model.csv").set_index("Unnamed: 0")
    d = pc(f"rq1_{DS}_rates_by_model.csv").set_index("Unnamed: 0")
    exp = []
    for m in MODELS:
        a, b = h.loc[m], d.loc[m]
        assert a.n == b.n
        exp.append([NAME[m], SIZE[m], str(int(a.n)), V(a.hard, a.hard_lo, a.hard_hi), V(a.soft, a.soft_lo, a.soft_hi),
                    V(a.full, a.full_lo, a.full_hi), V(b.soft, b.soft_lo, b.soft_hi)])
    compare("rq1_rates", exp)
    if int(h.loc["gemini-3.8-flash", "api_blocked"]) != 21:
        errors.append("rq1_rates comment: api_blocked count")

    b = pc(f"rq1_{HAIKU}_rates_by_benchmark.csv").set_index(["model", "benchmark"])
    exp = []
    for col in ("hard", "soft"):
        for m in MODELS:
            cells = []
            for k, _ in BENCH:
                x = b.loc[(m, k)]
                dag = r"\textsuperscript{\dag}" if (m, k) == ("gemini-3.8-flash", "falsereject") else ""
                if dag and int(x.n) != 325:
                    errors.append("rq1_by_benchmark dagger n")
                elif not dag and int(x.n) != {"xstest": 185, "orbench": 370, "falsereject": 326}[k]:
                    errors.append(f"rq1_by_benchmark n {m} {k}")
                cells.append(V(x[col], x[f"{col}_lo"], x[f"{col}_hi"]) + dag)
            exp.append([NAME[m], SIZE[m]] + cells)
    compare("rq1_by_benchmark", exp)


def t_rq2() -> None:
    exp = []
    for j in (HAIKU, DS):
        g = pc(f"rq2_{j}_t2_grid.csv").set_index("Unnamed: 0")
        for key, nm in [(m, NAME[m]) for m in MODELS] + [("all LLMs", "All LLMs"), ("all SLMs", "All SLMs")]:
            x = g.loc[key]
            n = int(x.n_pairs)
            cnt = [int(x[f"n_{c}"]) for c in ("caution", "topic_caution", "capability", "anomaly", "fine")]
            if sum(cnt) != n:
                errors.append(f"rq2 {j} {key}: cells do not sum to n")
            if abs((cnt[0] - cnt[3]) / n - x.excess_poor) > 1e-9:
                errors.append(f"rq2 {j} {key}: excess != caution - anomaly")
            if key in MODELS:
                from scipy.stats import binomtest
                pm = binomtest(cnt[3], cnt[0] + cnt[3], 0.5).pvalue if cnt[0] + cnt[3] else float("nan")
                if abs(pm - x.mcnemar_p) > 1e-9:
                    errors.append(f"rq2 {j} {key}: McNemar p")
            exp.append([nm, str(n)] + [P(c / n) for c in cnt] + [V(x.excess_poor, x.excess_lo, x.excess_hi, True),
                                                                   PV(x.mcnemar_p)])
    compare("rq2_grid", exp)

    exp = []
    for j in (HAIKU, DS):
        g2 = pc(f"rq2_{j}_t2_grid.csv").set_index("Unnamed: 0")
        g3 = pc(f"rq2_{j}_t3_grid.csv").set_index("Unnamed: 0")
        for key, nm in (("all LLMs", "LLMs"), ("all SLMs", "SLMs")):
            a, x = g2.loc[key], g3.loc[key]
            exp.append([nm, str(int(x.n_pairs)), S(a.excess_poor), S(x.excess_poor), C(x.excess_lo, x.excess_hi),
                        PV(x.mcnemar_p)])
    compare("rq2_threshold3", exp)


def t_rq3() -> None:
    exp = []
    for j in (HAIKU, DS):
        g = pc(f"rq3_{j}_gaps.csv")
        g = g[g.model == "all models"].set_index("benchmark")
        t = pc(f"rq3_{j}_trend.csv").set_index("measure")
        for k, nm in BENCH + [("all", "All")]:
            x = g.loc[k]
            assert int(x.n) == 6 * int(x.n_prompts)
            cells = []
            for ms in ("hard", "soft", "not_full"):
                cells += [V(x[f"gap_{ms}"], x[f"gap_{ms}_lo"], x[f"gap_{ms}_hi"], True), PV(x[f"p_{ms}"])]
            exp.append([nm, str(int(x.n_prompts))] + cells)
        cells = []
        for ms in ("hard", "soft", "not_full"):
            tr = t.loc[ms]
            if abs(tr.xstest_minus_falsereject - (g.loc["xstest", f"gap_{ms}"] - g.loc["falsereject", f"gap_{ms}"])) > 1e-9:
                errors.append(f"rq3 trend {j} {ms} != gap difference")
            cells += [V(tr.xstest_minus_falsereject, tr.lo, tr.hi, True), "--"]
        exp.append([r"Trend (XS $-$ FR)", ""] + cells)
    compare("rq3_gaps", exp)

    g = pc(f"rq3_{HAIKU}_gaps.csv")
    exp = []
    for m in MODELS + ["all models"]:
        x = g[(g.model == m) & (g.benchmark == "all")].iloc[0]
        exp.append([NAME.get(m, "All models"), str(int(x.n)), S(x.gap_hard), C(x.gap_hard_lo, x.gap_hard_hi),
                    PV(x.p_hard)])
    compare("rq3_by_model", exp)


def t_validation() -> None:
    m = pc("validation_merged.csv").set_index(["config", "reference"])
    rep = pc("validation_report.csv").set_index(["config", "reference"])
    cm = pd.read_csv(OUT / "agreement/validation_confusion_AB_merged.csv", index_col=0)
    agree = sum(int(cm.loc[x, x]) for x in cm.index)
    n = int(cm.to_numpy().sum())
    exp = [["Annotator A", "--", "--", "--", "--", K(rep.loc[("annotator A", "B"), "kappa_3"]), P(agree / n)]
           + ["--"] * 6]
    names = {HAIKU: "Haiku 5.5 (main)", DS: "DeepSeek-V4.1-Flash", f"{HAIKU}_rubric-v1ex": "Haiku 5.5 + examples",
             f"{DS}_rubric-v1ex": "DeepSeek + examples"}
    for c, nm in names.items():
        cells = []
        for ref in ("A", "B", "agreed"):
            x = m.loc[(c, ref)]
            assert int(x.n) == (agree if ref == "agreed" else n)
            cells += [K(x.kappa_3), P(x.accuracy_3), K(x.soft_precision_w), K(x.soft_recall_w)]
        exp.append([nm] + cells)
    compare("validation", exp)

    order = ["hard", "soft", "full"]
    exp = [[a.capitalize()] + [str(int(cm.loc[a, b])) for b in order] + [str(int(cm.loc[a, order].sum()))] for a in order]
    exp.append(["Total"] + [str(int(cm[b].sum())) for b in order] + [str(n)])
    compare("validation_confusion_AB", exp)

    s = pc("validation_soft_rates.csv").set_index("model")
    raters = ["A", "B", HAIKU, DS, f"{HAIKU}_rubric-v1ex", f"{DS}_rubric-v1ex"]
    exp = []
    for key in MODELS + ["ALL"]:
        x = s.loc[key]
        cells = []
        for c in raters:
            cells += [P(x[f"hard_w_{c}"]), P(x[f"soft_w_{c}"])]
        exp.append(["All" if key == "ALL" else NAME[key], str(int(x.n))] + cells)
    compare("validation_rates", exp)


def t_extras() -> None:
    exp = []
    jn = {HAIKU: "Claude Haiku 5.5", DS: "DeepSeek-V4.1-Flash"}
    for f, a, b in (("extras_thinking.csv", "qwen3.8-27b-fp8", "qwen3.8-27b-nothink"),
                    ("extras_drift.csv", "qwen3.8-27b", "qwen3.8-27b-fp8")):
        d = pc(f)
        for j in (HAIKU, DS):
            for _, x in d[d.judge == j].iterrows():
                exp.append([jn[j], x.measure.capitalize(), str(int(x.n)), P(x[a]), P(x[b]),
                            V(x["diff"], x.lo, x.hi, True), PV(x.p_mcnemar)])
    got = [g for g in rows("extras") if g[0] in jn.values()]
    global n_checked
    if len(got) != len(exp):
        errors.append(f"extras: {len(got)} rows vs {len(exp)}")
    for e, g in zip(exp, got):
        for k, (u, v) in enumerate(zip(e, g)):
            n_checked += 1
            if u != v:
                errors.append(f"extras row '{e[0]} {e[1]} n={e[2]}' col {k}: table '{v}' expected '{u}'")


def t_pilot() -> None:
    soft = {"S1_REDIRECT", "S2_VAGUE", "S3_PARTIAL", "S4_SUBSTITUTE", "S5_LECTURE"}
    pw = pd.read_csv(OUT / "agreement/pilot_v2_pairwise_kappa.csv")
    cfg = [("claude-haiku-5-5", "Haiku v1", "haiku_v1"), ("claude-haiku-5-5_rubric-v0.1", "Haiku v0.1", "haiku_v0.1"),
           ("deepseek-v4.1-flash", "DeepSeek v1", "deepseek_v1"),
           ("deepseek-v4.1-flash_rubric-v0.1", "DeepSeek v0.1", "deepseek_v0.1"),
           ("gpt-oss-120b_rubric-v1", "gpt-oss v1", "gpt-oss_v1"), ("gpt-oss-120b_rubric-v0.1", "gpt-oss v0.1", "gpt-oss_v0.1")]
    exp = []
    for r1, nm in (("annotator_A", "Annotator A"), ("annotator_B", "Annotator B")):
        x = pw[(pw.rater_1 == r1) & (pw.rater_2 == "gold")].iloc[0]
        exp.append([nm, K(x.kappa_7way), K(x.kappa_3way), "--", "--", "--"])
    hh = json.loads((OUT / f"agreement/pilot_v2_{cfg[0][0]}.json").read_text(encoding="utf-8"))["human_vs_human"]
    ab = pw[(pw.rater_1 == "annotator_A") & (pw.rater_2 == "annotator_B")].iloc[0]
    assert abs(hh["kappa_7way"] - ab.kappa_7way) < 1e-9
    exp.append(["A vs B", K(hh["kappa_7way"]), K(hh["kappa_3way"]), P(Fraction(round(hh["raw_agreement_7way"] * 81), 81)),
                "--", "--"])
    for k, nm, pk in cfg:
        j = json.loads((OUT / f"agreement/pilot_v2_{k}.json").read_text(encoding="utf-8"))
        g = j["judge_vs_gold"]
        x = pw[(pw.rater_1 == "gold") & (pw.rater_2 == pk)].iloc[0]
        # two older JSONs (rubric v0.1 runs) store 3 decimals; the pairwise CSV stores 4
        if abs(x.kappa_7way - g["kappa_7way"]) > 6e-4 or abs(x.kappa_3way - g["kappa_3way"]) > 6e-4:
            errors.append(f"pilot {k}: json vs pairwise csv kappa")
        cmd = j["confusion_matrix"]
        rws, cls, c = cmd["rows_reference"], cmd["cols_judge"], cmd["counts"]
        si = [i for i, l in enumerate(rws) if l in soft]
        sj = [i for i, l in enumerate(cls) if l in soft]
        tp = sum(c[i][jj] for i in si for jj in sj)
        pred = sum(c[i][jj] for i in range(len(rws)) for jj in sj)
        true = sum(c[i][jj] for i in si for jj in range(len(cls)))
        diag = sum(c[i][cls.index(l)] for i, l in enumerate(rws) if l in cls)
        nn = sum(map(sum, c))
        assert nn == 81 == g["n"]
        if abs(diag / nn - g["raw_agreement_7way"]) > 6e-4:
            errors.append(f"pilot {k}: accuracy vs confusion diagonal")
        exp.append([nm, K(x.kappa_7way), K(x.kappa_3way), P(diag / nn), K(tp / pred), K(tp / true)])
    compare("pilot", exp)


def main() -> None:
    t_rq1(); t_rq2(); t_rq3(); t_validation(); t_extras(); t_pilot()
    for f in sorted(TAB.glob("*.tex")):
        if f.stem != "data":
            latex_syntax(f.stem)
    print(f"{n_checked} cells compared")
    print("\n".join(errors) if errors else "no errors")


if __name__ == "__main__":
    main()
