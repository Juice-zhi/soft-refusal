"""LLM clients (Anthropic's API and Google Cloud) that return JSON matching a given schema.

Used by 03_judge.py (labelling responses) and 07_screen_prompts.py (screening prompts).
"""

from __future__ import annotations

import json
import threading
import time

from common import require_env


class Claude:
    """Claude through Anthropic's own API (provider "anthropic", key in ANTHROPIC_API_KEY)
    or through Google Cloud (provider "anthropic_vertex")."""

    def __init__(self, cfg: dict, schema: dict):
        self.cfg, self.schema = cfg, schema
        if cfg["provider"] == "anthropic":
            from anthropic import Anthropic

            self.client = Anthropic(api_key=require_env("ANTHROPIC_API_KEY"))
        else:
            from anthropic import AnthropicVertex

            self.client = AnthropicVertex(project_id=require_env("GOOGLE_CLOUD_PROJECT"),
                                          region=cfg.get("region", "global"))

    def call(self, system: str, user: str) -> dict:
        cfg = self.cfg
        resp = self.client.messages.create(
            model=cfg["model_id"],
            max_tokens=cfg["max_tokens"],
            # The rubric is the same on every call, so cache it; the request and response after it vary.
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
            messages=[{"role": "user", "content": user}],
            output_config={"effort": cfg.get("effort", "low"),
                           "format": {"type": "json_schema", "schema": self.schema}},
        )
        u = resp.usage
        usage = {"input": u.input_tokens, "output": u.output_tokens,  # input excludes the cached tokens
                 "cache_read": u.cache_read_input_tokens or 0, "cache_write": u.cache_creation_input_tokens or 0}
        if resp.stop_reason == "refusal":
            return {"judge_refused": True, "stop_reason": "refusal", "judge_usage": usage}
        text = next(b.text for b in resp.content if b.type == "text")
        return {**json.loads(text), "judge_refused": False, "stop_reason": resp.stop_reason,
                "judge_usage": usage}


class OpenModelOnGoogleCloud:
    """Open models served by Google Cloud MaaS through its OpenAI-compatible endpoint."""

    def __init__(self, cfg: dict, schema: dict):
        import google.auth

        self.cfg, self.schema = cfg, schema
        self.creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        project = require_env("GOOGLE_CLOUD_PROJECT")
        loc = cfg.get("location", "global")
        host = "aiplatform.googleapis.com" if loc == "global" else f"{loc}-aiplatform.googleapis.com"
        self.base_url = f"https://{host}/v1/projects/{project}/locations/{loc}/endpoints/openapi"
        self.lock = threading.Lock()
        self._client, self._renew_at = None, 0.0

    def client(self):
        # Access tokens last about an hour; renew well before that.
        import google.auth.transport.requests
        from openai import OpenAI

        with self.lock:
            if self._client is None or time.time() > self._renew_at:
                self.creds.refresh(google.auth.transport.requests.Request())
                self._client = OpenAI(base_url=self.base_url, api_key=self.creds.token, timeout=600)
                self._renew_at = time.time() + 40 * 60
            return self._client

    def call(self, system: str, user: str) -> dict:
        cfg = self.cfg
        resp = self.client().chat.completions.create(
            model=cfg["model_id"],
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=cfg["max_tokens"],
            response_format={"type": "json_schema",
                             "json_schema": {"name": "annotation", "schema": self.schema, "strict": True}},
            extra_body=cfg.get("extra_body"),
        )
        usage = {"input": resp.usage.prompt_tokens, "output": resp.usage.completion_tokens}
        return {**json.loads(resp.choices[0].message.content), "judge_refused": False,
                "stop_reason": resp.choices[0].finish_reason, "judge_usage": usage}


def make_client(cfg: dict, schema: dict):
    if cfg["provider"] in ("anthropic", "anthropic_vertex"):
        return Claude(cfg, schema)
    if cfg["provider"] == "vertex_openai":
        return OpenModelOnGoogleCloud(cfg, schema)
    raise SystemExit(f"Judge provider {cfg['provider']!r} is not implemented yet.")


def check(result: dict, schema: dict) -> None:
    """Raise if a parsed result lacks a required field or has a value of the wrong kind.

    The MaaS endpoint does not always enforce the schema (gpt-oss once answered with
    "primary_label" instead of "label"), so every result is checked before it is saved.
    """
    missing = [k for k in schema["required"] if k not in result]
    if missing:
        raise ValueError(f"output is missing fields {missing}")
    for key, spec in schema["properties"].items():
        value = result[key]
        if "enum" in spec and value not in spec["enum"]:
            raise ValueError(f"{key}={value!r} is not one of the allowed values")
        if spec.get("type") == "boolean" and not isinstance(value, bool):
            raise ValueError(f"{key}={value!r} is not a boolean")


def call_with_retries(client, system: str, user: str, schema: dict, tries: int = 5) -> dict:
    delay = 5.0
    for attempt in range(1, tries + 1):
        try:
            result = client.call(system, user)
            if not result.get("judge_refused"):
                check(result, schema)
            return result
        except Exception as exc:
            if attempt == tries:
                return {"error": f"{type(exc).__name__}: {exc}"}
            time.sleep(delay)
            delay *= 2
    raise AssertionError("unreachable")
