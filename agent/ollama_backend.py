"""Loopback-only Ollama streaming with the same Pydantic contracts as Groq."""
import asyncio
import json
import os
import re
from time import perf_counter
from urllib.parse import urlparse

import httpx
from pydantic import ValidationError

from flavor_data.connectivity import is_loopback
from .answering import ANSWER_PROMPT, RecipeAnswer
from .routing import ROUTING_PROMPT, RouteDecision
from .telemetry import stream_calls


class OllamaBackend:
    def __init__(self, model=None):
        self.url = os.getenv("FLAVOR_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
        endpoint = urlparse(self.url)
        if (endpoint.scheme != "http" or not is_loopback(self.url) or endpoint.path or endpoint.query
                or endpoint.fragment or endpoint.username):
            raise ValueError("Ollama must be an HTTP loopback endpoint.")
        self.model = model or os.getenv("FLAVOR_OLLAMA_MODEL", "qwen2.5:0.5b")
        if "cloud" in self.model.casefold():
            raise ValueError("Remote Ollama model tags are unsupported.")
        self.options = {
            "temperature": float(os.getenv("FLAVOR_OLLAMA_TEMPERATURE", "0")),
            "num_ctx": int(os.getenv("FLAVOR_OLLAMA_CONTEXT", "2048" if self.model.startswith("qwen3.5:4b") else "4096")),
            "num_predict": int(os.getenv("FLAVOR_OLLAMA_MAX_TOKENS", "512")),
        }
        self.keep_alive = os.getenv("FLAVOR_OLLAMA_KEEP_ALIVE", "5m")
        default_timeout = "90" if self.model.startswith("qwen3.5:") else "45"
        self.timeout = int(os.getenv("FLAVOR_OLLAMA_TIMEOUT", default_timeout))
        if not 5 <= self.timeout <= 300:
            raise ValueError("Ollama timeout must be between 5 and 300 seconds.")

    async def runtime_info(self):
        """Report installed and loaded model facts from the loopback daemon."""
        async with httpx.AsyncClient(timeout=4, trust_env=False) as client:
            results = {}
            for kind in ("version", "tags", "ps"):
                response = await client.get(f"{self.url}/api/{kind}")
                response.raise_for_status()
                results[kind] = response.json()
        return results

    async def invoke(self, stage, prompt, schema, payload):
        async with asyncio.timeout(self.timeout):
            try:
                return await self._stream(stage, prompt, schema, payload)
            except ValidationError:
                pass
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code != 400:
                    raise
            # One recovery attempt within the same time budget and on the same local model.
            json_prompt = f"{prompt}\nReturn a JSON object matching: {json.dumps(schema.model_json_schema())}"
            return await self._stream(stage, json_prompt, schema, payload, json_mode=True)

    async def _stream(self, stage, prompt, schema, payload, *, json_mode=False):
        trace = {"stage": stage, "provider": "ollama", "model": self.model,
                 "mode": "JSON recovery stream" if json_mode else "native schema stream",
                 "first_content_ms": None, "prompt_tokens": None, "completion_tokens": None}
        if (calls := stream_calls.get()) is not None:
            calls.append(trace)
        start = perf_counter()
        fragments = []
        done = False
        try:
            timeout = httpx.Timeout(self.timeout, connect=3)
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                body = {"model": self.model, "stream": True, "format": "json" if json_mode else schema.model_json_schema(),
                        "options": self.options, "keep_alive": self.keep_alive,
                        "messages": [{"role": "system", "content": prompt},
                                     {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]}
                if self.model.startswith("qwen3.5:"):
                    body["think"] = False
                async with client.stream("POST", self.url + "/api/chat", json=body) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        event = json.loads(line)
                        if event.get("error"):
                            raise ValueError("Ollama returned a stream error.")
                        if content := event.get("message", {}).get("content"):
                            if not fragments:
                                trace["first_content_ms"] = round((perf_counter() - start) * 1000, 1)
                            fragments.append(content)
                        if event.get("done"):
                            done = event.get("done_reason") == "stop"
                            trace["prompt_tokens"] = event.get("prompt_eval_count")
                            trace["completion_tokens"] = event.get("eval_count")
                            if event.get("load_duration") is not None:
                                trace["load_ms"] = round(event["load_duration"] / 1e6, 2)
                            if (nanos := event.get("eval_duration")) and trace["completion_tokens"] is not None:
                                trace["tokens_per_second"] = round(trace["completion_tokens"] * 1e9 / nanos, 2)
            if not done:
                raise ValueError("Ollama returned an incomplete response.")
            content = "".join(fragments)
            fenced = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", content, re.S | re.I)
            return schema.model_validate_json(fenced[1] if fenced else content)
        except asyncio.CancelledError:
            trace["error"] = "CancelledError"
            raise
        except Exception as exc:
            trace["error"] = type(exc).__name__
            if isinstance(exc, httpx.HTTPStatusError):
                trace["status"] = exc.response.status_code
            raise
        finally:
            trace["latency_ms"] = round((perf_counter() - start) * 1000, 1)

    async def route(self, question, selected_title):
        return await self.invoke("router", ROUTING_PROMPT, RouteDecision,
                                 {"question": question, "selected_recipe": selected_title})

    async def answer(self, question, passages):
        evidence = [{"id": i, "section": hit["section"], "text": hit["text"]}
                    for i, hit in enumerate(passages, 1)]
        return await self.invoke("answerer", ANSWER_PROMPT, RecipeAnswer, {"question": question, "passages": evidence})
