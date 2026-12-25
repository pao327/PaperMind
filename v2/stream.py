"""DeepSeek SSE transport with sanitized errors and final token usage."""

import json
import requests

from papermind.rag import GenerationError


def complete_stream(client, messages, on_delta):
    text, usage, finished = [], None, None
    try:
        with client.session.post(
            client.url, headers={"Authorization": f"Bearer {client.key}"},
            json={"model": client.model, "messages": messages, "stream": True,
                  "stream_options": {"include_usage": True}},
            timeout=client.timeout, stream=True, allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                raise GenerationError(f"DeepSeek returned HTTP {response.status_code}.")
            for line in response.iter_lines():
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                event = json.loads(payload)
                if event.get("usage"):
                    usage = {k: v for k, v in event["usage"].items()
                             if k in ("prompt_tokens", "completion_tokens", "total_tokens",
                                      "prompt_cache_hit_tokens", "prompt_cache_miss_tokens") and type(v) is int}
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {}).get("content")
                    if delta:
                        text.append(delta)
                        on_delta(delta)
                    if choice.get("finish_reason"):
                        finished = choice["finish_reason"]
    except (requests.RequestException, ValueError, TypeError, AttributeError, KeyError):
        raise GenerationError("DeepSeek stream failed.") from None
    answer = "".join(text).strip()
    if finished != "stop" or not answer:
        raise GenerationError("DeepSeek returned an incomplete stream.")
    return answer, usage
