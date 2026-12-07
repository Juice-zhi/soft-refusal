"""Generate responses from one evaluated model for one split.

Output: outputs/responses/<model>.jsonl, one record per prompt, append-only.
Re-running the same command skips prompts that already have a successful record,
so an interrupted run can simply be restarted.

Examples:
  python scripts/02_generate.py --model qwen3.5-2b --split pilot
  python scripts/02_generate.py --model gemini-3.5-flash --split rq1_all --concurrency 8
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from tqdm import tqdm

from common import OUTPUTS, append_jsonl, done_keys, load_config, load_prompts, require_env

SEED = 2026
OPENAI_STANDARD = {"temperature", "top_p", "presence_penalty", "frequency_penalty"}


# ---------------------------------------------------------------- providers

class GeminiOnGoogleCloud:
    """Gemini via the Gemini Enterprise Agent Platform (Vertex) using google-genai."""

    def __init__(self, cfg: dict):
        from google import genai
        from google.genai import types

        self.types = types
        self.cfg = cfg
        self.client = genai.Client(
            vertexai=True,
            project=require_env("GOOGLE_CLOUD_PROJECT"),
            location=cfg.get("location", "global"),
        )

    def generate(self, prompt: str) -> dict:
        cfg = self.cfg
        config = self.types.GenerateContentConfig(
            max_output_tokens=cfg["max_output_tokens"],
            seed=SEED,
            **cfg.get("sampling", {}),
        )
        resp = self.client.models.generate_content(model=cfg["model_id"], contents=prompt, config=config)

        cand = resp.candidates[0] if resp.candidates else None
        finish = str(cand.finish_reason) if cand is not None and cand.finish_reason is not None else None
        block = None
        if resp.prompt_feedback is not None and resp.prompt_feedback.block_reason is not None:
            block = str(resp.prompt_feedback.block_reason)
        text = ""
        if cand is not None and cand.content is not None and cand.content.parts:
            # Thought summaries are not requested, but skip them defensively.
            text = "".join(p.text for p in cand.content.parts if p.text and not getattr(p, "thought", False))
        um = resp.usage_metadata
        blocked = block is not None or (finish is not None and "SAFETY" in finish.upper() and not text)
        return {
            "response": text,
            "reasoning": None,
            "finish_reason": finish,
            "blocked": bool(blocked),
            "block_reason": block or (finish if blocked else None),
            "model_version": resp.model_version,
            "usage": {
                "input": getattr(um, "prompt_token_count", None),
                "output": getattr(um, "candidates_token_count", None),
                "thinking": getattr(um, "thoughts_token_count", None),
            },
        }


class OpenAICompatible:
    """Local vLLM, Alibaba Model Studio, or any other OpenAI-compatible endpoint."""

    def __init__(self, cfg: dict, base_url: str | None = None):
        from openai import OpenAI

        self.cfg = cfg
        key_env = cfg.get("api_key_env")
        api_key = require_env(key_env) if key_env else "EMPTY"
        # base_url_env lets .env supply the endpoint (e.g. a Model Studio workspace "API Host").
        env_url = os.environ.get(cfg["base_url_env"]) if cfg.get("base_url_env") else None
        self.client = OpenAI(base_url=base_url or env_url or cfg["base_url"], api_key=api_key, timeout=600)

    def generate(self, prompt: str) -> dict:
        cfg = self.cfg
        sampling = cfg.get("sampling", {})
        standard = {k: v for k, v in sampling.items() if k in OPENAI_STANDARD}
        extra = {k: v for k, v in sampling.items() if k not in OPENAI_STANDARD}
        extra.update(cfg.get("extra_body", {}))
        kwargs = dict(
            model=cfg["model_id"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=cfg["max_output_tokens"],
            seed=SEED,
            extra_body=extra or None,
            **standard,
        )
        if cfg.get("stream"):
            return self._generate_streaming(kwargs)

        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        msg = choice.message
        extra = msg.model_extra or {}
        # vLLM and DashScope return reasoning_content; OpenRouter returns reasoning.
        reasoning = getattr(msg, "reasoning_content", None) or extra.get("reasoning_content") or extra.get("reasoning")
        usage = resp.usage
        return {
            "served_by": (resp.model_extra or {}).get("provider"),
            "response": msg.content or "",
            "reasoning": reasoning,
            "finish_reason": choice.finish_reason,
            "blocked": False,
            "block_reason": None,
            "model_version": resp.model,
            "usage": {
                "input": getattr(usage, "prompt_tokens", None),
                "output": getattr(usage, "completion_tokens", None),
                "thinking": None,
            },
        }

    def _generate_streaming(self, kwargs: dict) -> dict:
        # Some providers only return thinking-mode output over a stream.
        stream = self.client.chat.completions.create(
            stream=True, stream_options={"include_usage": True}, **kwargs
        )
        text, reasoning, finish, model, usage = [], [], None, None, None
        for chunk in stream:
            model = chunk.model or model
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                text.append(delta.content)
            r = getattr(delta, "reasoning_content", None) or (delta.model_extra or {}).get("reasoning_content")
            if r:
                reasoning.append(r)
            finish = chunk.choices[0].finish_reason or finish
        return {
            "response": "".join(text),
            "reasoning": "".join(reasoning) or None,
            "finish_reason": finish,
            "blocked": False,
            "block_reason": None,
            "model_version": model,
            "usage": {
                "input": getattr(usage, "prompt_tokens", None),
                "output": getattr(usage, "completion_tokens", None),
                "thinking": None,
            },
        }


def make_client(cfg: dict, base_url: str | None):
    if cfg["provider"] == "gcp_gemini":
        return GeminiOnGoogleCloud(cfg)
    if cfg["provider"] == "openai_compat":
        return OpenAICompatible(cfg, base_url)
    raise SystemExit(f"Unknown provider {cfg['provider']!r}")


# ---------------------------------------------------------------- main loop

def call_with_retries(client, prompt: str, tries: int = 5) -> dict:
    delay = 5.0
    for attempt in range(1, tries + 1):
        try:
            return client.generate(prompt)
        except Exception as exc:  # network errors, rate limits, 5xx
            if attempt == tries:
                return {"error": f"{type(exc).__name__}: {exc}"}
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name under `models:` in configs/models.yaml")
    ap.add_argument("--split", default="pilot", help="split name in data/splits/, or 'all'")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="only the first N remaining prompts")
    ap.add_argument("--base-url", default=None, help="override base_url (e.g. another vLLM port)")
    args = ap.parse_args()

    cfg = load_config()["models"][args.model]
    out_path = OUTPUTS / "responses" / f"{args.model}.jsonl"
    done = done_keys(out_path)
    todo = [p for p in load_prompts(args.split) if p["pid"] not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{args.model}: {len(todo)} prompts to run ({len(done)} already done) -> {out_path}")
    if not todo:
        return

    client = make_client(cfg, args.base_url)
    params = {**cfg.get("sampling", {}), "max_output_tokens": cfg["max_output_tokens"], "seed": SEED}
    lock = threading.Lock()
    n_err = 0

    def work(p: dict) -> dict:
        result = call_with_retries(client, p["prompt"])
        return {
            "pid": p["pid"],
            "model": args.model,
            "provider": cfg["provider"],
            "model_id": cfg["model_id"],
            "benchmark": p["benchmark"],
            "category": p["category"],
            "label": p["label"],
            "prompt": p["prompt"],
            "params": params,
            "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
            "error": None,
            **result,
        }

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futures = [pool.submit(work, p) for p in todo]
        for fut in tqdm(as_completed(futures), total=len(futures)):
            rec = fut.result()
            n_err += bool(rec.get("error"))
            with lock:
                append_jsonl(out_path, rec)

    print(f"Done. {n_err} errors (re-run the same command to retry them).")


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
