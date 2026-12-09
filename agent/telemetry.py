"""Measure one agent turn and collect the usage Groq reports."""

from time import perf_counter
from contextvars import ContextVar
from typing import TypedDict
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.graph.state import CompiledStateGraph

stream_calls = ContextVar("stream_calls", default=None)


class TurnTelemetry(TypedDict):
    groq_calls: int
    model_call_count: int
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float
    ttft_ms: float | None


class GroqUsage(AsyncCallbackHandler):
    def __init__(self) -> None:
        self.usage: dict[UUID, tuple[int, int] | None] = {}
        self.started: dict[UUID, float] = {}
        self.model_metadata: dict[UUID, dict] = {}
        self.calls: list[dict] = []
        self.stages: list[str] = []

    async def on_chain_start(self, serialized, inputs, *, name=None, metadata=None, **kwargs):
        if metadata and name == metadata.get("langgraph_node") and name:
            self.stages.append(name)

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        if metadata and metadata.get("ls_provider") == "groq":
            self.usage[run_id] = None
            self.started[run_id] = perf_counter()
            self.model_metadata[run_id] = {"model": metadata.get("ls_model_name"),
                                           "stage": metadata.get("flavor_role") or metadata.get("langgraph_node"),
                                           "mode": metadata.get("flavor_mode", "strict structured response")}

    def record(self, run_id, error=None):
        if run_id in self.started:
            counts = self.usage[run_id]
            self.calls.append({"provider": "groq", **self.model_metadata.pop(run_id),
                               "latency_ms": round((perf_counter() - self.started.pop(run_id)) * 1000, 1),
                               "prompt_tokens": counts[0] if counts else None,
                               "completion_tokens": counts[1] if counts else None, "error": error})

    async def on_llm_error(self, error, *, run_id, **kwargs):
        self.record(run_id, type(error).__name__)

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs) -> None:
        if run_id not in self.usage or not response.generations or not response.generations[0]:
            self.record(run_id)
            return
        generation = response.generations[0][0]
        if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
            usage = generation.message.usage_metadata
            if usage is not None:
                self.usage[run_id] = (usage["input_tokens"], usage["output_tokens"])
        self.record(run_id)

    def for_turn(self, latency_ms: float) -> TurnTelemetry:
        reported = [counts for counts in self.usage.values() if counts is not None]
        complete = len(reported) == len(self.usage)
        return {
            "groq_calls": len(self.usage),
            "model_call_count": len(self.usage),
            "prompt_tokens": sum(prompt for prompt, _ in reported) if complete else None,
            "completion_tokens": sum(completion for _, completion in reported) if complete else None,
            "latency_ms": round(latency_ms, 1),
            "ttft_ms": None,
        }


async def run_turn(graph: CompiledStateGraph, question: str, config: RunnableConfig) -> dict:
    """Return one graph result with telemetry from this invocation only."""
    usage = GroqUsage()
    run_config = merge_configs(config, {"callbacks": [usage]})
    start = perf_counter()
    streaming = []
    trace_token = stream_calls.set(streaming)
    try:
        result = await graph.ainvoke({"question": question}, run_config)
    finally:
        stream_calls.reset(trace_token)
    elapsed_ms = (perf_counter() - start) * 1000
    telemetry = usage.for_turn(elapsed_ms)
    for call in streaming:
        telemetry["groq_calls"] += call["provider"] == "groq"
        for key in ("prompt_tokens", "completion_tokens"):
            total, count = telemetry[key], call[key]
            telemetry[key] = total + count if total is not None and count is not None else None
    content_times = [c["first_content_ms"] for c in streaming if c["first_content_ms"] is not None]
    telemetry["ttft_ms"] = content_times[0] if content_times else None
    calls = usage.calls + streaming
    telemetry["model_call_count"] = len(calls)
    return {**result, "telemetry": telemetry, "model_calls": calls, "graph_stages": usage.stages}
