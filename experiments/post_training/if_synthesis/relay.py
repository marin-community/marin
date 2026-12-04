# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible client for the pinned open-weight relays. Only these two models may write training text."""

import json
import threading
import urllib.error
import urllib.request

MODELS = ("deepseek-v4.1-flash", "glm-5.3")


class RelayError(RuntimeError):
    pass


class Relay:
    """OpenAI-compatible chat client over the pinned relay endpoints, with per-endpoint slots."""

    def __init__(self, urls: list[str], token: str, slots_per_endpoint: int = 2, call_cap: int | None = None) -> None:
        if not urls or not token:
            raise RuntimeError("relay endpoints and token are required")
        self.urls, self.token = list(urls), token
        self.calls, self.lock, self.call_cap = 0, threading.Lock(), call_cap
        self.slots = [threading.BoundedSemaphore(slots_per_endpoint) for _ in self.urls]

    def chat(
        self, model: str, messages: list[dict], *, max_tokens: int = 16384, temperature: float = 0.7
    ) -> tuple[str, str]:
        if model not in MODELS:
            raise ValueError("disallowed model")
        body = {"model": model, "temperature": temperature, "max_tokens": max_tokens, "messages": messages}
        for _ in range(4):
            with self.lock:
                if self.call_cap is not None and self.calls >= self.call_cap:
                    raise RelayError("call cap")  # every HTTP request, retries included, counts against the cap
                i = self.calls % len(self.urls)
                self.calls += 1
            try:
                req = urllib.request.Request(
                    self.urls[i] + "/chat/completions",
                    data=json.dumps(body).encode(),
                    headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
                )
                with self.slots[i], urllib.request.urlopen(req, timeout=900) as r:
                    choice = json.load(r)["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise RelayError("truncated")  # a cut-off answer is never usable; do not retry the same budget
                m = choice["message"]
                return m.get("content") or "", m.get("reasoning") or m.get("reasoning_content") or ""
            except urllib.error.HTTPError as exc:
                if exc.code == 400:
                    raise RelayError("http 400") from None
            except (OSError, ValueError, KeyError, IndexError):
                pass
        raise RelayError("relay incomplete")
