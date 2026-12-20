"""Provider chain: Groq -> OpenRouter -> Pollinations (opt-in). Every failure is explicit."""
import json
import random
import time
from dataclasses import dataclass

import httpx


class LLMUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Provider:
    name: str
    url: str
    model: str
    key: str | None = None


def providers_from(s) -> list[Provider]:
    out = []
    if s.groq_api_key:
        out.append(Provider("groq", "https://api.groq.com/openai/v1/chat/completions", s.llm_model, s.groq_api_key))
    if s.openrouter_api_key:
        out.append(Provider("openrouter", "https://openrouter.ai/api/v1/chat/completions", s.openrouter_model, s.openrouter_api_key))
    if s.enable_pollinations:
        out.append(Provider("pollinations", "https://text.pollinations.ai/openai", "openai"))
    return out


class LLMClient:
    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, providers: list[Provider], timeout_s: float = 7.0, transport=None, sleep=time.sleep):
        self.providers, self.timeout_s, self.sleep = providers, timeout_s, sleep
        self._http = httpx.Client(transport=transport)

    def complete_json(self, system: str, user: str, deadline: float) -> tuple[dict, str]:
        """Returns (parsed JSON object, 'provider:model'). Never exceeds the monotonic deadline by design."""
        errors = []
        for p in self.providers:
            for attempt in range(2):
                left = deadline - time.monotonic()
                if left <= 0.5:
                    raise LLMUnavailable("time budget used up; " + "; ".join(errors))
                try:
                    r = self._http.post(
                        p.url, timeout=min(self.timeout_s, left),
                        headers={"Authorization": f"Bearer {p.key}"} if p.key else {},
                        json={"model": p.model, "temperature": 0.2, "response_format": {"type": "json_object"},
                              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
                    if r.status_code in self.RETRYABLE and attempt == 0:
                        self.sleep(min(0.4 + random.random() * 0.4, max(0.0, left - 0.5)))
                        continue
                    r.raise_for_status()
                    text = r.json()["choices"][0]["message"]["content"]
                    data = json.loads(text[text.index("{"): text.rindex("}") + 1])
                    return data, f"{p.name}:{p.model}"
                except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as exc:
                    errors.append(f"{p.name}: {type(exc).__name__}")
                    if isinstance(exc, httpx.TransportError) and attempt == 0:
                        continue
                    break
        raise LLMUnavailable("; ".join(errors) or "no provider configured")
