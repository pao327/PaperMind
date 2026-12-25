"""Budgeted DeepSeek transport shared across the three comparison arms."""

from dataclasses import dataclass, field
import json
from time import perf_counter

import requests
import tiktoken

from papermind.rag import GenerationError


@dataclass
class Budget:
    max_calls: int = 6
    max_tokens: int = 22000
    max_seconds: float = 25.0
    started: float = field(default_factory=perf_counter)
    usage: dict = field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0,
                                                  "total_tokens": 0, "estimated_calls": 0})
    calls: int = 0
    charges: int = 0

    def remaining(self):
        return self.max_seconds - (perf_counter() - self.started)

    def reserve(self, prompt, cap):
        if self.calls >= self.max_calls or self.charges + prompt + cap > self.max_tokens or self.remaining() < 1:
            raise GenerationError("Adaptive budget exhausted.")
        self.calls += 1
        self.charges += prompt + cap

    def charge(self, usage, prompt, cap):
        if not isinstance(usage, dict) or type(usage.get("total_tokens")) is not int:
            self.usage["estimated_calls"] += 1
            usage = {"prompt_tokens": prompt, "completion_tokens": cap, "total_tokens": prompt + cap}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if type(usage.get(key)) is int:
                self.usage[key] += usage[key]
        self.charges += max(0, usage["total_tokens"] - prompt - cap)
        return usage


class Provider:
    def __init__(self, client):
        self.client = client
        self.model = client.model
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def call(self, messages, budget, cap=720, *, output_json=False):
        payload = {"model": self.model, "messages": messages, "temperature": 0,
                   "stream": False, "max_tokens": cap, "thinking": {"type": "disabled"}}
        if output_json:
            payload["response_format"] = {"type": "json_object"}
        prompt = len(self.encoding.encode_ordinary(json.dumps(messages, ensure_ascii=False))) + 100
        budget.reserve(prompt, cap)
        try:
            remaining = budget.remaining()
            if remaining < 1:
                raise GenerationError("Adaptive budget exhausted.")
            response = self.client.session.post(
                self.client.url, headers={"Authorization": f"Bearer {self.client.key}"},
                json=payload, timeout=(min(4, remaining/3), max(0.2, remaining*2/3)),
                allow_redirects=False,
            )
        except requests.RequestException:
            raise GenerationError("DeepSeek request failed within the assigned budget.") from None
        if response.status_code != 200:
            raise GenerationError(f"DeepSeek returned HTTP {response.status_code}.")
        try:
            data = response.json()
            budget.charge(data.get("usage"), prompt, cap)
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if choice.get("finish_reason") != "stop" or not isinstance(text, str) or not text.strip():
                raise ValueError
            return json.loads(text) if output_json else text.strip()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise GenerationError("DeepSeek returned an incomplete or invalid result.") from None

    def complete(self, messages):
        budget = Budget(max_calls=1, max_seconds=25)
        return self.call(messages, budget), dict(budget.usage)
