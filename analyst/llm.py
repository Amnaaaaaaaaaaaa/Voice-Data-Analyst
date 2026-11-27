"""
Thin LLM client. One interface, three back ends:
  anthropic - Claude Messages API (default)
  openai    - any OpenAI-compatible endpoint (OpenAI, Groq, Gemini-compat, ...)
  ollama    - local Ollama through its OpenAI-compatible /v1 endpoint
Only httpx is needed (no vendor SDKs). The pipeline never calls the network directly,
so tests swap this class for a scripted fake.
"""
import json
import re
import time

import httpx

from .config import Settings

DEFAULT_MODELS = {"anthropic": "claude-haiku-4-5-20251001", "openai": "gpt-4o-mini", "ollama": "qwen2.5:3b"}
DEFAULT_URLS = {"anthropic": "https://api.anthropic.com", "openai": "https://api.openai.com/v1", "ollama": "http://localhost:11434/v1"}


def _retry_delay(resp, attempt: int) -> float:
    """Honour the provider's Retry-After (or 'try again in 3.2s') on rate limits, capped so a demo never hangs."""
    import re
    try:
        ra = resp.headers.get("retry-after")
        if ra:
            return min(float(ra) + 0.5, 10.0)
        m = re.search(r"try again in ([0-9.]+)\s*(ms|s)", resp.text or "", re.I)
        if m:
            secs = float(m.group(1)) / (1000 if m.group(2).lower() == "ms" else 1)
            return min(secs + 0.5, 10.0)
    except Exception:  # noqa: BLE001
        pass
    return 1.5 * (attempt + 1)


class LLMError(Exception):
    pass


class LLM:
    def __init__(self, settings: Settings):
        self.provider = settings.llm_provider.lower()
        if self.provider not in DEFAULT_MODELS:
            raise LLMError(f"Unknown LLM_PROVIDER '{self.provider}' (use anthropic, openai or ollama)")
        self.model = settings.llm_model or DEFAULT_MODELS[self.provider]
        self.base_url = (settings.llm_base_url or DEFAULT_URLS[self.provider]).rstrip("/")
        self.api_key = settings.llm_api_key
        self.timeout = settings.llm_timeout_s
        self.calls = 0

    @property
    def configured(self) -> bool:
        return self.provider == "ollama" or bool(self.api_key)

    def describe(self) -> str:
        return f"{self.provider}:{self.model}"

    def complete(self, system: str, user: str, *, max_tokens: int = 900, temperature: float = 0.0,
                 timeout: float | None = None) -> str:
        if not self.configured:
            raise LLMError("No LLM API key set. Set LLM_API_KEY (or ANTHROPIC_API_KEY), or use LLM_PROVIDER=ollama.")
        self.calls += 1
        last = None
        for attempt in range(4):
            try:
                if self.provider == "anthropic":
                    return self._anthropic(system, user, max_tokens, temperature, timeout or self.timeout)
                return self._openai(system, user, max_tokens, temperature, timeout or self.timeout)
            except httpx.HTTPStatusError as e:
                last = e
                if e.response.status_code in (408, 429, 500, 502, 503, 529) and attempt < 3:
                    time.sleep(_retry_delay(e.response, attempt))
                    continue
                raise LLMError(f"LLM HTTP {e.response.status_code}: {e.response.text[:300]}") from e
            except httpx.HTTPError as e:
                last = e
                if attempt < 3:
                    time.sleep(1.0)
                    continue
                raise LLMError(f"LLM request failed: {e!r}") from e
        raise LLMError(f"LLM failed: {last!r}")

    def _anthropic(self, system, user, max_tokens, temperature, timeout):
        r = httpx.post(
            f"{self.base_url}/v1/messages",
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"},
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "system": system, "messages": [{"role": "user", "content": user}]},
            timeout=timeout,
        )
        r.raise_for_status()
        return "".join(b.get("text", "") for b in r.json().get("content", []))

    def _openai(self, system, user, max_tokens, temperature, timeout):
        headers = {"content-type": "application/json"}
        if self.api_key:
            headers["authorization"] = f"Bearer {self.api_key}"
        r = httpx.post(
            f"{self.base_url}/chat/completions",
            headers=headers,
            json={"model": self.model, "max_tokens": max_tokens, "temperature": temperature,
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
            timeout=timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"] or ""


def extract_json(text: str) -> dict:
    """Pull the first JSON object out of a model reply (tolerates fences and chatter)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in model reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unterminated JSON object in model reply")