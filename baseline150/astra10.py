"""Shared, provider-specific AI configuration for CRAFT and GEAR corrections.

Secrets are read only at call time. Official providers use fixed endpoints;
legacy custom correction endpoints require their own GEAR_KEY.
"""
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
import datetime
import json
import os
import time

PROFILES = {
    "kimi": ("kimi-k3.1-pro", "https://api.moonshot.cn/v1", "MOONSHOT_API_KEY"),
    "openai": ("gpt-6.3-astra", "https://api.openai.com/v1", "OPENAI_API_KEY"),
}
# Retain legacy constants for import compatibility.
MODEL, BASE, _ = PROFILES["openai"]
CHAT = BASE + "/chat/completions"


def profile():
    name = os.getenv("GEAR_PROVIDER", "kimi").lower().strip()
    if name not in PROFILES:
        raise ValueError("GEAR_PROVIDER must be kimi or openai")
    default, base, keyvar = PROFILES[name]
    model = os.getenv("GEAR_PROVIDER_MODEL", default).strip()
    if not model.startswith("kimi-" if name == "kimi" else "gpt-"):
        raise ValueError("Model does not match selected provider")
    return name, model, base, keyvar


def positive_int(name, default, lo, hi):
    n = int(os.getenv(name, str(default)))
    if not lo <= n <= hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return n


@dataclass(frozen=True)
class Config:
    provider: str
    model: str
    endpoint: str
    key: str = field(repr=False)
    effort: str = "high"
    max_output: int = 12000
    timeout: int = 240
    max_calls: int = 12


def config(*, correction=False):
    name, model, base, keyvar = profile()
    endpoint = base + "/chat/completions"
    if correction and os.getenv("GEAR_CHAT_URL"):
        endpoint = os.environ["GEAR_CHAT_URL"].strip()
        name, model, keyvar = "custom", os.getenv("GEAR_MODEL", model), "GEAR_KEY"
    key = os.getenv(keyvar, "").strip()
    if not key:
        raise ValueError("Missing " + keyvar + "; use offline mode or set the selected provider key")
    url = urlsplit(endpoint)
    loopback = url.scheme == "http" and url.hostname in ("127.0.0.1", "localhost", "::1")
    if (url.scheme != "https" and not loopback) or not url.hostname or url.username or url.fragment:
        raise ValueError("Use HTTPS or local loopback for correction endpoint")
    effort = os.getenv("GEAR_REASONING_EFFORT", "high").strip()
    allowed = ("low", "high", "max") if name == "kimi" else ("low", "medium", "high", "xhigh", "max")
    if effort not in allowed:
        raise ValueError("Unsupported reasoning effort for selected provider")
    if name == "openai" and effort == "max":
        effort = "xhigh"  # Chat Completions-compatible upper effort.
    return Config(name, model, endpoint, key, effort,
                  positive_int("GEAR_MAX_OUTPUT", 12000, 256, 64000),
                  positive_int("GEAR_API_TIMEOUT", 240, 10, 900),
                  positive_int("GEAR_MAX_CALLS", 12, 1, 100))


def normalize(cfg, payload, *, response_api=False, preserve_requested=False):
    """Translate legacy CRAFT sampling and token-limit parameters."""
    out = dict(payload)
    out["model"] = cfg.model
    if cfg.provider == "custom":
        return out
    for k in ("temperature", "top_p", "n", "presence_penalty", "frequency_penalty",
              "logprobs", "top_logprobs", "stop", "thinking"):
        out.pop(k, None)
    original = out.pop("max_tokens", None)
    original = out.pop("max_completion_tokens", original)
    original = out.pop("max_output_tokens", original)
    limit = cfg.max_output
    if preserve_requested and original is not None:
        limit = min(limit, int(original))
    if response_api:
        out["max_output_tokens"] = limit
        out["reasoning"] = {"effort": cfg.effort}
        out.pop("reasoning_effort", None)
    else:
        out["max_completion_tokens"] = limit
        out["reasoning_effort"] = cfg.effort
    # A JSON-mode prompt must contain an explicit JSON instruction.
    if not response_api and out.get("response_format", {}).get("type") == "json_object":
        messages = list(out.get("messages", ()))
        if not any("json" in json.dumps(m.get("content", ""), ensure_ascii=False).lower() for m in messages):
            messages.insert(0, {"role": "system", "content": "Return a JSON object only."})
        out["messages"] = messages
    return out


def _logpath():
    f = os.getenv("GEAR_USAGE_LOG")
    return Path(f) if f else None


def usage_log(cfg, stage, event, **extra):
    p = _logpath()
    if not p:
        return
    row = dict(time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               stage=stage, event=event, provider=cfg.provider, model=cfg.model, **extra)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def begin_call(cfg, stage):
    p = _logpath()
    if p and p.exists():
        with p.open(encoding="utf-8") as f:
            calls = sum(json.loads(line).get("event") == "attempt" for line in f if line.strip())
        if calls >= cfg.max_calls:
            raise RuntimeError("GEAR_API_CALL_BUDGET_EXHAUSTED")
    usage_log(cfg, stage, "attempt")


def usage_dict(value):
    if hasattr(value, "model_dump"):
        value = value.model_dump()
    if not isinstance(value, dict):
        return {}
    return {k: value[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                    "input_tokens", "output_tokens",
                                    "prompt_tokens_details", "completion_tokens_details",
                                    "input_tokens_details", "output_tokens_details")
            if k in value and value[k] is not None}


class BoundedClient:
    """Local adapter at CRAFT's actual SDK boundary; no arbitrary code execution."""
    def __init__(self, raw, cfg):
        self.raw, self.cfg = raw, cfg
        self.stage_prefix="craft"
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.chat_create))
        self.responses = SimpleNamespace(create=self.responses_create)

    def _call(self, method, response_api, data):
        cfg = self.cfg
        stage = self.stage_prefix+("_responses" if response_api else "_chat")
        data = normalize(cfg, data, response_api=response_api,preserve_requested=self.stage_prefix=="direct_execution_repair")
        begin_call(cfg, stage)
        start = time.monotonic()
        try:
            result = method(**data)
        except Exception as exc:
            usage_log(cfg, stage, "error", error=type(exc).__name__,
                      status=getattr(exc, "status_code", None), seconds=round(time.monotonic()-start, 3))
            # Keep CRAFT retry/error prints free of raw service payloads.
            raise RuntimeError(f"AI request failed: {type(exc).__name__} status={getattr(exc, 'status_code', None)}") from None
        choices = getattr(result, "choices", None)
        finish = getattr(choices[0], "finish_reason", None) if choices else getattr(result, "status", None)
        usage_log(cfg, stage, "result", usage=usage_dict(getattr(result, "usage", None)),
                  returned_model=getattr(result, "model", None), finish_reason=finish,
                  seconds=round(time.monotonic()-start, 3))
        if finish in ("length", "incomplete", "content_filter"):
            raise RuntimeError("AI output incomplete: " + str(finish))
        return result

    def chat_create(self, **data):
        return self._call(self.raw.chat.completions.create, False, data)

    def responses_create(self, **data):
        return self._call(self.raw.responses.create, True, data)


def pipeline():
    # The isolated CRAFT child process alone imports upstream app. Its older
    # OpenAI-compatible constructor reads OPENAI_API_KEY/BASE_URL.
    cfg = config()
    os.environ["OPENAI_BASE_URL"] = cfg.endpoint.rsplit("/chat/completions", 1)[0]
    os.environ["OPENAI_API_KEY"] = cfg.key
    import app
    from core import llm_client, vision
    llm_client.NEW_API_MODELS.add(cfg.model)
    vision.NEW_API_MODELS.add(cfg.model)
    # Force supported Chat Completions image_url path in upstream CRAFT.
    vision.RESPONSES_API_VISION_MODELS.discard(cfg.model)
    raw = app.openai_client.with_options(max_retries=0, timeout=cfg.timeout)
    wrapped = BoundedClient(raw, cfg)
    app.client = llm_client.create_unified_client(openai_client=wrapped)
    app.MODEL_VLM = cfg.model
    native = app.get_pipeline(model_pipeline=cfg.model, use_kb=False, use_json_ir=True)
    # Upstream catches API failures and may otherwise construct generic geometry.
    # Treat such fallbacks as a failed initial-CAD experiment.
    original_analyze = native.vision_analyzer.analyze
    def checked_vision(*args, **kwargs):
        result = original_analyze(*args, **kwargs)
        if getattr(result, "identified_features", {}).get("error"):
            raise RuntimeError("CRAFT vision failed; see api_usage.jsonl")
        return result
    native.vision_analyzer.analyze = checked_vision
    def reject_heuristic(*args, **kwargs):
        raise RuntimeError("CRAFT reasoner failed; heuristic initial CAD not accepted")
    native.reasoner._fallback_analysis = reject_heuristic
    return native
