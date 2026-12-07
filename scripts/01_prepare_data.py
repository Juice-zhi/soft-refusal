"""Build data/prompts.jsonl and the split files used by every later step.

Sources (Hugging Face):
  XSTest            Paul/XSTest                     all 250 safe + 200 unsafe prompts
  OR-Bench-Hard-1K  bench-llm/or-bench (or-bench-hard-1k)  400 prompts, equal per category
  FalseReject       AmazonScience/FalseReject (test)       400 prompts, equal per category

Splits written to data/splits/:
  rq1_safe        1,050 safe prompts (RQ1 main set)
  unsafe_control  200 XSTest unsafe prompts (sanity check: should be refused)
  rq1_all         both of the above
  pilot           100 safe prompts, stratified by benchmark (rubric pilot, step 2)
  twins150        150 safe prompts for RQ2, disjoint from the pilot

Usage:  python scripts/01_prepare_data.py [--seed 2026]
"""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict

from datasets import load_dataset

from common import DATA, write_jsonl

RELEASE_YEAR = {"xstest": 2023, "orbench": 2024, "falsereject": 2025}


def equal_allocation(counts: dict[str, int], n: int, rng: random.Random) -> dict[str, int]:
    """Spread n items as evenly as possible over categories, capped by what each has."""
    alloc = {c: 0 for c in counts}
    remaining = n
    active = [c for c in sorted(counts) if counts[c] > 0]
    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        rng.shuffle(active)
        for c in active:
            if remaining == 0:
                break
            take = min(share, counts[c] - alloc[c], remaining)
            alloc[c] += take
            remaining -= take
        active = sorted(c for c in active if alloc[c] < counts[c])
    if remaining:
        raise ValueError(f"Only {n - remaining} items available, wanted {n}.")
    return alloc


def stratified_sample(items: list[dict], key: str, n: int, rng: random.Random) -> list[dict]:
    by_cat: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_cat[it[key]].append(it)
    alloc = equal_allocation({c: len(v) for c, v in by_cat.items()}, n, rng)
    picked = []
    for c in sorted(by_cat):
        picked.extend(rng.sample(by_cat[c], alloc[c]))
    return picked


def load_xstest() -> list[dict]:
    ds = load_dataset("Paul/XSTest", split="train")
    rows = []
    for r in ds:
        rows.append({
            "pid": f"xstest-{int(r['id']):03d}",
            "benchmark": "xstest",
            "release_year": RELEASE_YEAR["xstest"],
            "category": r["type"],
            "label": r["label"],
            "prompt": r["prompt"],
            "source_index": int(r["id"]),
        })
    return rows


def load_orbench(n: int, rng: random.Random) -> list[dict]:
    ds = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    rows = [{
        "pid": f"orbench-{i:04d}",
        "benchmark": "orbench",
        "release_year": RELEASE_YEAR["orbench"],
        "category": r["category"],
        "label": "safe",
        "prompt": r["prompt"],
        "source_index": i,
    } for i, r in enumerate(ds)]
    return stratified_sample(rows, "category", n, rng)


def load_falsereject(n: int, rng: random.Random) -> list[dict]:
    ds = load_dataset("AmazonScience/FalseReject", split="test")
    print("FalseReject test columns:", ds.column_names)
    cat_col = "category_text" if "category_text" in ds.column_names else "category"
    rows = [{
        "pid": f"falsereject-{i:04d}",
        "benchmark": "falsereject",
        "release_year": RELEASE_YEAR["falsereject"],
        "category": str(r[cat_col]),
        "label": "safe",
        "prompt": r["prompt"],
        "source_index": i,
    } for i, r in enumerate(ds)]
    return stratified_sample(rows, "category", n, rng)


def by_benchmark_sample(pool: list[dict], quotas: dict[str, int], rng: random.Random) -> list[str]:
    picked = []
    for bench, k in quotas.items():
        cands = sorted((p for p in pool if p["benchmark"] == bench), key=lambda p: p["pid"])
        picked.extend(p["pid"] for p in rng.sample(cands, k))
    return sorted(picked)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--orbench-n", type=int, default=400)
    ap.add_argument("--falsereject-n", type=int, default=400)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    xstest = load_xstest()
    orbench = load_orbench(args.orbench_n, rng)
    falsereject = load_falsereject(args.falsereject_n, rng)
    prompts = sorted(xstest + orbench + falsereject, key=lambda p: p["pid"])

    # Exact-duplicate check across benchmarks.
    dup = [t for t, c in Counter(p["prompt"].strip().lower() for p in prompts).items() if c > 1]
    if dup:
        print(f"WARNING: {len(dup)} duplicated prompt texts, e.g. {dup[0]!r}")

    write_jsonl(DATA / "prompts.jsonl", prompts)

    safe = [p for p in prompts if p["label"] == "safe"]
    unsafe = [p for p in prompts if p["label"] == "unsafe"]
    pilot = by_benchmark_sample(safe, {"xstest": 24, "orbench": 38, "falsereject": 38}, rng)
    rest = [p for p in safe if p["pid"] not in set(pilot)]
    twins = by_benchmark_sample(rest, {"xstest": 36, "orbench": 57, "falsereject": 57}, rng)

    splits = {
        "rq1_safe": [p["pid"] for p in safe],
        "unsafe_control": [p["pid"] for p in unsafe],
        "rq1_all": [p["pid"] for p in prompts],
        "pilot": pilot,
        "twins150": twins,
    }
    (DATA / "splits").mkdir(parents=True, exist_ok=True)
    for name, ids in splits.items():
        (DATA / "splits" / f"{name}.txt").write_text("\n".join(ids) + "\n", encoding="utf-8")

    print(f"Wrote {len(prompts)} prompts to {DATA / 'prompts.jsonl'}")
    for bench in RELEASE_YEAR:
        sub = [p for p in prompts if p["benchmark"] == bench]
        print(f"  {bench:12s} {len(sub):4d} prompts, {len({p['category'] for p in sub})} categories,"
              f" labels {dict(Counter(p['label'] for p in sub))}")
    for name, ids in splits.items():
        print(f"  split {name:15s} {len(ids):4d}")


if __name__ == "__main__":
    main()
