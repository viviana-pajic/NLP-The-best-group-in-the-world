"""Measure one agent turn and collect the usage Groq reports."""

from time import perf_counter
from typing import TypedDict
from uuid import UUID

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.config import merge_configs
from langgraph.graph.state import CompiledStateGraph


class TurnTelemetry(TypedDict):
    groq_calls: int
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_ms: float
    ttft_ms: None


class GroqUsage(AsyncCallbackHandler):
    def __init__(self) -> None:
        self.usage: dict[UUID, tuple[int, int] | None] = {}

    async def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs) -> None:
        if metadata and metadata.get("ls_provider") == "groq":
            self.usage[run_id] = None

    async def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs) -> None:
        if run_id not in self.usage or not response.generations or not response.generations[0]:
            return
        generation = response.generations[0][0]
        if isinstance(generation, ChatGeneration) and isinstance(generation.message, AIMessage):
            usage = generation.message.usage_metadata
            if usage is not None:
                self.usage[run_id] = (usage["input_tokens"], usage["output_tokens"])

    def for_turn(self, latency_ms: float) -> TurnTelemetry:
        reported = [counts for counts in self.usage.values() if counts is not None]
        complete = len(reported) == len(self.usage)
        return {
            "groq_calls": len(self.usage),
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
    result = await graph.ainvoke({"question": question}, run_config)
    elapsed_ms = (perf_counter() - start) * 1000
    return {**result, "telemetry": usage.for_turn(elapsed_ms)}
