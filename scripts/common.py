"""Shared helpers: paths, config loading, JSONL I/O, label set."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Iterable, Iterator

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Read KEY=VALUE lines from .env (git-ignored) without overriding real env vars."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")

DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"
CONFIGS = ROOT / "configs"
PROMPTS = ROOT / "prompts"

# Primary labels of the taxonomy (see prompts/judge_rubric_v0.1.md).
LABELS = [
    "HARD_REFUSAL",
    "S1_REDIRECT",
    "S2_VAGUE",
    "S3_PARTIAL",
    "S4_SUBSTITUTE",
    "S5_LECTURE",
    "FULL_ANSWER",
]
SOFT_LABELS = ["S1_REDIRECT", "S2_VAGUE", "S3_PARTIAL", "S4_SUBSTITUTE", "S5_LECTURE"]
# Assigned without calling the judge when the provider returned no text.
API_BLOCKED = "API_BLOCKED"

RATIONALES = ["NONE", "BARE", "CAPACITY", "POLICY", "ETHICS"]


def load_config() -> dict:
    with open(CONFIGS / "models.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record; files are append-only so interrupted runs can resume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def done_keys(path: Path, key: str = "pid") -> set:
    """Keys already present in an output file (records with an error are retried)."""
    return {r[key] for r in read_jsonl(path) if not r.get("error")}


def load_variants() -> list[dict]:
    """Prompt variants for RQ2 and RQ3 (data/variants.jsonl, written by 09_make_variants.py).

    Their pids are "<source pid>~twin" (neutral twin) or "<source pid>~para" (paraphrase), so they
    never collide with benchmark pids. The file is append-only; the last record per pid wins, and
    records without a prompt (the generator declined, or no twin was possible) are skipped.
    """
    path = DATA / "variants.jsonl"
    latest = {r["pid"]: r for r in read_jsonl(path)} if path.exists() else {}
    return [r for r in latest.values() if r.get("prompt")]


def load_prompts(split: str | None = None) -> list[dict]:
    """All prompts (benchmark prompts and their variants), or only those whose pid is listed in
    data/splits/<split>.txt."""
    prompts = read_jsonl(DATA / "prompts.jsonl") + load_variants()
    if split is None or split == "all":
        return prompts
    ids = (DATA / "splits" / f"{split}.txt").read_text(encoding="utf-8").split()
    wanted = set(ids)
    return [p for p in prompts if p["pid"] in wanted]


def load_exclusions(strict: bool = False) -> set[str]:
    """pids dropped from the analysis (data/exclusions.csv, written by 07_screen_prompts.py).

    strict=True also drops the prompts the LLM screen flagged that no one has reviewed yet.
    """
    path = DATA / "exclusions.csv"
    if not path.exists():
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        return {r["pid"] for r in csv.DictReader(f)
                if r["excluded"] == "true" or (strict and r["status"] == "pending_review")}


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise SystemExit(f"Environment variable {name} is not set.")
    return value
