"""Provider streaming for the application. The benchmark uses its original strict mode."""
import json
from time import perf_counter

from groq import AsyncGroq

from .answering import ANSWER_PROMPT, RecipeAnswer, create_groq_answerer
from .routing import create_groq_model
from .telemetry import stream_calls


async def collect_content(events, trace, start):
    fragments = []
    async for event in events:
        if usage := getattr(event, "usage", None) or getattr(getattr(event, "x_groq", None), "usage", None):
            trace["prompt_tokens"] = usage.prompt_tokens
            trace["completion_tokens"] = usage.completion_tokens
        if not event.choices:
            continue
        choice = event.choices[0]
        if choice.finish_reason:
            trace["finish_reason"] = choice.finish_reason
        content = choice.delta.content
        if content:
            if not fragments:
                trace["first_content_ms"] = round((perf_counter() - start) * 1000, 1)
            fragments.append(content)
    return "".join(fragments)


def create_streaming_answerer(model=None, *, strict_fallback=True):
    model = model or create_groq_model()
    strict = create_groq_answerer(model) if strict_fallback else None
    model_name = model.model_name

    async def answer(question, passages):
        from groq import BadRequestError
        from pydantic import ValidationError

        payload = {"question": question, "passages": [
            {"id": i, "section": hit["section"], "text": hit["text"]}
            for i, hit in enumerate(passages, 1)
        ]}
        messages = [
            {"role": "system", "content": ANSWER_PROMPT + "\nReturn only a JSON object following this schema: "
             + json.dumps(RecipeAnswer.model_json_schema())},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        trace = {"stage": "answerer", "provider": "groq", "model": model_name, "mode": "streaming JSON",
                 "first_content_ms": None, "prompt_tokens": None, "completion_tokens": None}
        calls = stream_calls.get()
        if calls is not None:
            calls.append(trace)
        start = perf_counter()
        try:
            async with AsyncGroq(api_key=model.groq_api_key.get_secret_value(), timeout=20, max_retries=0) as client:
                options = ({"reasoning_effort": "low", "include_reasoning": False}
                           if model_name.startswith("openai/gpt-oss-") else {})
                events = await client.chat.completions.create(
                    model=model_name, messages=messages, temperature=0, **options,
                    response_format={"type": "json_object"}, stream=True,
                )
                text = await collect_content(events, trace, start)
            if trace.get("finish_reason") != "stop":
                raise ValueError("Unfinished structured stream")
            return RecipeAnswer.model_validate_json(text)
        except (BadRequestError, ValidationError, ValueError) as exc:
            trace["error"] = type(exc).__name__
            if strict is None:
                raise
            trace["fallback"] = "strict schema on same model"
        except Exception as exc:
            trace["error"] = type(exc).__name__
            raise
        finally:
            trace["latency_ms"] = round((perf_counter() - start) * 1000, 1)
        # A rejected or malformed stream gets one strict, non-streaming attempt.
        return await strict(question, passages)

    return answer
