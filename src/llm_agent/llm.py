"""OpenRouter client with a permanent response cache (a rerun never calls the API twice)."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from pathlib import Path

import requests

from src import config
from src.agents.news_sentiment import OPENROUTER_URL, load_api_key

logger = logging.getLogger(__name__)

MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"
# Paid models allowed after the user approved them (2026-11-29, test window only, no reasoning).
PAID_ALLOWED = {"anthropic/claude-haiku-5.5"}
# Local models served by Ollama (free, offline): model id "ollama/<name>", e.g. "ollama/qwen3:8b".
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/chat")
# Local models served by Unsloth Studio (free, GPU): model id "studio/<repo>",
# e.g. "studio/unsloth/Inkling-2-Mini-GGUF".
# The model must already be loaded in Studio. Inkling needs reasoning_effort "low": "none" breaks its JSON output.
STUDIO_URL = os.environ.get("STUDIO_URL", "http://127.0.0.1:8888/v1/chat/completions")
STUDIO_REASONING_EFFORT = os.environ.get("STUDIO_REASONING_EFFORT", "low")
CACHE_PATH = config.DATA_DIR / "external" / "llm_agent_responses.jsonl"
TIMEOUT = 180
MAX_RETRIES = 8
REASONING_TOKENS = 2000
_lock = threading.Lock()


def env_model() -> str:
    """OPENROUTER_MODEL from the environment, else from .env, else the free default."""
    if os.environ.get("OPENROUTER_MODEL"):
        return os.environ["OPENROUTER_MODEL"]
    env = config.PROJECT_ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "OPENROUTER_MODEL" and value.strip():
                return value.strip().strip('"').strip("'")
    return MODEL


def _key(model: str, system: str, user: str) -> str:
    return hashlib.sha256(f"{model}\n{system}\n{user}".encode()).hexdigest()


class QuotaExhausted(RuntimeError):
    """The free-model daily request limit is used up: rerun tomorrow, the cache resumes the run."""


def model_cache_path(model: str) -> Path:
    """One cache file per model, so parallel runs of different models never write to the same file.
    The two models used first (Nemotron, Haiku) keep the original shared file."""
    if model in (MODEL, "anthropic/claude-haiku-5.5"):
        return CACHE_PATH
    slug = model.split("/")[-1].replace(":", "_").removesuffix("-GGUF")
    return CACHE_PATH.with_name(f"llm_agent_responses_{slug}.jsonl")


class CachedLLM:
    def __init__(
        self,
        model: str | None = None,
        cache_path: Path | None = None,
        offline: bool = False,
        max_calls: int | None = None,
    ):
        self.model = model or env_model()
        self.max_calls = max_calls  # stop before the free daily quota (1,000 requests) is reached
        cache_path = cache_path or model_cache_path(self.model)
        self.studio = self.model.startswith("studio/")
        self.local = self.model.startswith("ollama/") or self.studio
        if not (self.local or self.model.endswith(":free") or self.model in PAID_ALLOWED):
            raise ValueError(f"model {self.model} is neither free nor approved")
        self.reasoning = self.model.endswith(":free")  # paid model: answer directly, no hidden reasoning
        self.cache_path = cache_path
        self.offline = offline
        self.cache: dict[str, dict] = {}
        if cache_path.exists():
            for line in cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:  # parallel runs append to one file; a rare interleaved line is skipped
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    self.cache[rec["key"]] = rec
        self.api_key = None if (offline or self.local) else load_api_key()
        self.session = requests.Session()
        self.calls = 0
        self.cost = 0.0

    def ask(self, system: str, user: str, max_tokens: int = 1500) -> str:
        key = _key(self.model, system, user)
        if key in self.cache:
            return self.cache[key]["text"]
        if self.offline:
            raise KeyError("response not cached and offline mode is on")
        if self.max_calls is not None and self.calls >= self.max_calls:
            raise QuotaExhausted(f"stopped at the --max-calls cap of {self.max_calls} new calls")
        text, usage = self._post(system, user, max_tokens)
        self.cost += float(usage.get("cost") or 0.0)
        rec = {
            "key": key,
            "model": self.model,
            "text": text,
            "ts": time.time(),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost"),
        }
        with _lock:
            self.cache[key] = rec
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            with self.cache_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
        self.calls += 1
        return text

    def _post_ollama(self, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
        """Local model: no thinking, JSON mode, deterministic sampling."""
        payload = {
            "model": self.model.removeprefix("ollama/"),
            "stream": False,
            "think": False,
            "format": "json",
            "options": {"temperature": 0, "seed": 0, "num_predict": max_tokens},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.post(OLLAMA_URL, json=payload, timeout=TIMEOUT)
                data = resp.json()
                text = (data.get("message") or {}).get("content") or ""
                if text.strip():
                    return text, {
                        "prompt_tokens": data.get("prompt_eval_count"),
                        "completion_tokens": data.get("eval_count"),
                        "cost": 0.0,
                    }
                logger.info("empty Ollama answer, retry %d", attempt)
            except (requests.RequestException, ValueError) as exc:
                logger.info("Ollama error %s, retry %d", type(exc).__name__, attempt)
            time.sleep(5)
        raise RuntimeError("Ollama kept failing (is `ollama serve` running?)")

    def _post_studio(self, system: str, user: str, max_tokens: int) -> tuple[str, dict]:
        payload = {
            "model": self.model.removeprefix("studio/"),
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens + 2000,
            "reasoning_effort": STUDIO_REASONING_EFFORT,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                data = self.session.post(STUDIO_URL, json=payload, timeout=TIMEOUT).json()
                text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                if text.strip():
                    u = data.get("usage") or {}
                    return text, {
                        "prompt_tokens": u.get("prompt_tokens"),
                        "completion_tokens": u.get("completion_tokens"),
                        "cost": 0.0,
                    }
                logger.info("empty Studio answer %s, retry %d", str(data)[:150], attempt)
            except (requests.RequestException, ValueError) as exc:
                logger.info("Studio error %s, retry %d", type(exc).__name__, attempt)
            time.sleep(5)
        raise RuntimeError("Unsloth Studio kept failing (is the model loaded?)")

    def _post(self, system: str, user: str, max_tokens: int) -> str:
        if self.studio:
            return self._post_studio(system, user, max_tokens)
        if self.local:
            return self._post_ollama(system, user, max_tokens)
        # The model thinks before answering; its hidden reasoning counts against max_tokens, so cap the
        # reasoning and leave room for the JSON answer.
        payload = {
            "model": self.model,
            "temperature": 0,
            "seed": 0,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.reasoning:
            payload["max_tokens"] += REASONING_TOKENS
            payload["reasoning"] = {"max_tokens": REASONING_TOKENS}
        wait = 10.0
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.post(
                    OPENROUTER_URL,
                    json=payload,
                    timeout=TIMEOUT,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "X-Title": "BTC single LLM agent (student project)",
                    },
                )
                data = resp.json() if resp.status_code == 200 else None
                if isinstance(data, dict) and data.get("choices"):
                    choice = data["choices"][0]
                    text = choice["message"].get("content") or ""
                    if text.strip():
                        return text, data.get("usage") or {}
                    if choice.get("finish_reason") == "length":  # ran out of tokens while thinking: give more
                        payload["max_tokens"] *= 2
                        logger.info("empty answer (length), retrying with max_tokens=%d", payload["max_tokens"])
                        continue
            except (requests.RequestException, ValueError) as exc:
                logger.info("network error %s, retry %d", type(exc).__name__, attempt)
            else:
                body = resp.text[:300].lower()
                if (resp.status_code == 429 and "per-day" in body) or "free-models-per-day" in body:
                    raise QuotaExhausted(resp.text[:300])
                logger.info("OpenRouter %s %s, retry %d", resp.status_code, resp.text[:150], attempt)
            time.sleep(wait)
            wait = min(wait * 2, 300)
        raise RuntimeError("OpenRouter kept failing")


def parse_action(text: str) -> tuple[str, str, bool]:
    """(action, reason, valid). Anything unreadable becomes HOLD (valid=False)."""
    from src.llm_agent.brief import ACTIONS

    try:
        m = re.search(r"\{.*\}", text, re.S)
        obj = json.loads(m.group(0) if m else text)
        action = str(obj.get("action", "")).strip().upper()
        if action in ACTIONS:
            return action, str(obj.get("reason", ""))[:400], True
    except (ValueError, AttributeError):
        pass
    m = re.search(r"\b(LONG|SHORT|FLAT|HOLD)\b", text.upper())
    if m:
        return m.group(1), text[:400], False
    return "HOLD", text[:400], False
