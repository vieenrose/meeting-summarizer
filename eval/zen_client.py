"""Chat client for the opencode zen gateway (OpenAI-compatible).

Kept separate from summarizer/pipeline.py so the shipped code keeps no network credentials and no
vendor-specific behaviour. The key is read from ~/.secrets/opencode_zen_key and never logged.
"""
import json
import os
import time
import urllib.error
import urllib.request
from typing import Dict, List

BASE_URL = os.environ.get("ZEN_BASE_URL", "https://opencode.ai/zen/v1")
KEY_PATH = os.path.expanduser("~/.secrets/opencode_zen_key")


def load_key() -> str:
    with open(KEY_PATH, encoding="utf-8") as f:
        return f.read().strip()


class ZenChat:
    def __init__(self, model: str, max_tokens: int = 900, temperature: float = 0.0,
                 timeout: int = 600, retries: int = 3, max_tokens_ceiling: int = 16000):
        self.model, self.max_tokens, self.temperature = model, max_tokens, temperature
        self.timeout, self.retries = timeout, retries
        self.max_tokens_ceiling = max_tokens_ceiling
        self._key = load_key()
        self.session_id = f"eval-{os.getpid()}-{int(time.time())}"
        self.last_error = None

    def _request(self, messages: List[Dict[str, str]]):
        """The gateway speaks three dialects and a model only answers on its own.

        Calling everything as OpenAI chat/completions made the whole Claude, Gemini and GPT range
        look unavailable with HTTP 500 - it was the wrong endpoint, not a missing entitlement.
        """
        if self.model.startswith("claude"):
            system = " ".join(m["content"] for m in messages if m["role"] == "system")
            body = {"model": self.model, "max_tokens": self.max_tokens,
                    "messages": [m for m in messages if m["role"] != "system"]}
            if system:
                body["system"] = system
            return (f"{BASE_URL}/messages", body,
                    {"x-api-key": self._key, "anthropic-version": "2023-06-01"})
        if self.model.startswith("gemini"):
            contents = [{"role": "model" if m["role"] == "assistant" else "user",
                         "parts": [{"text": m["content"]}]} for m in messages if m["role"] != "system"]
            body = {"contents": contents,
                    "generationConfig": {"maxOutputTokens": self.max_tokens,
                                         "temperature": self.temperature}}
            system = " ".join(m["content"] for m in messages if m["role"] == "system")
            if system:
                body["systemInstruction"] = {"parts": [{"text": system}]}
            return (f"{BASE_URL}/models/{self.model}:generateContent", body,
                    {"x-goog-api-key": self._key})
        if self.model.startswith("gpt"):
            parts = [f"{m['role']}: {m['content']}" for m in messages]
            return (f"{BASE_URL}/responses",
                    {"model": self.model, "input": "\n\n".join(parts),
                     "max_output_tokens": self.max_tokens},
                    {"Authorization": f"Bearer {self._key}"})
        return (f"{BASE_URL}/chat/completions",
                {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                 "temperature": self.temperature},
                {"Authorization": f"Bearer {self._key}"})

    @staticmethod
    def _truncated(data: dict) -> bool:
        """True when the model hit its output cap, in any of the three dialects."""
        for c in data.get("choices") or []:
            if c.get("finish_reason") == "length":
                return True
        if data.get("stop_reason") == "max_tokens":
            return True
        for c in data.get("candidates") or []:
            if c.get("finishReason") in ("MAX_TOKENS", "LENGTH"):
                return True
        return data.get("status") == "incomplete"

    @staticmethod
    def _extract(data: dict) -> str:
        if "choices" in data:                                   # OpenAI chat
            return (data["choices"][0].get("message", {}) or {}).get("content") or ""
        if "content" in data and isinstance(data["content"], list):     # Anthropic
            return "".join(b.get("text", "") for b in data["content"] if b.get("type") == "text")
        if "candidates" in data:                                # Google
            parts = (data["candidates"][0].get("content") or {}).get("parts") or []
            return "".join(p.get("text", "") for p in parts)
        if "output" in data:                                    # OpenAI responses
            texts = []
            for item in data["output"]:
                for c in item.get("content", []) or []:
                    if c.get("type") in ("output_text", "text"):
                        texts.append(c.get("text", ""))
            return "".join(texts)
        return ""

    def __call__(self, messages: List[Dict[str, str]]) -> str:
        url, payload, auth = self._request(messages)
        body = json.dumps(payload).encode()
        for attempt in range(self.retries + 2):
            req = urllib.request.Request(
                url, data=body,
                headers={"Content-Type": "application/json",
                         # Cloudflare rejects urllib's default signature with 403 code 1010
                         # before the request ever reaches the API.
                         "User-Agent": "meeting-summarizer/1.0 (+research eval)",
                         "Accept": "application/json",
                         # The gateway rejects a request with no session id (MissingSessionID).
                         "X-Session-ID": self.session_id, **auth})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    data = json.load(resp)
                text = self._extract(data)
                if text:
                    return text
                # A reasoning model can spend its whole budget thinking and return an empty
                # answer with finish_reason "length". Measured on minimax-m3: a longer notes
                # digest pushed it over 4000 tokens and the session lost its summary entirely.
                # Retry once with more room rather than recording an empty summary.
                if self._truncated(data) and self.max_tokens < self.max_tokens_ceiling:
                    self.max_tokens = min(self.max_tokens * 2, self.max_tokens_ceiling)
                    self.last_error = f"empty reply, retrying with max_tokens={self.max_tokens}"
                    body = json.dumps(self._request(messages)[1]).encode()
                    continue
                self.last_error = f"no text in reply: {str(data)[:200]}"
                return text
            except urllib.error.HTTPError as e:
                detail = e.read()[:300].decode("utf-8", "replace")
                self.last_error = f"HTTP {e.code}: {detail}"
                # 429 and 5xx are worth retrying; a 400 means this prompt will never be accepted.
                if e.code < 500 and e.code != 429:
                    return ""
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                self.last_error = f"{type(e).__name__}: {e}"
            if attempt < self.retries - 1:
                time.sleep(5 * (attempt + 1))
        return ""
