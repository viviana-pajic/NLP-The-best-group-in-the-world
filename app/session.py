"""Per-chat graph, checkpoint thread and event loop for Streamlit reruns."""
import asyncio
from os import getenv
from uuid import uuid4
from weakref import finalize

from langchain_core.callbacks import AsyncCallbackHandler

from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.model_config import build_model_options, default_specs, model_for
from agent.telemetry import run_turn


class NodeProgress(AsyncCallbackHandler):
    labels = {
        "plan_request": "Choosing a route…",
        "retrieve_recipe": "Searching recipes…",
        "answer_retrieval": "Preparing the recipe answer…",
        "show_recipe_steps": "Reading the saved instructions…",
        "scale_selected_recipe": "Checking the batch and serving count…",
        "suggest_pantry_recipes": "Checking pantry ingredients…",
        "convert_amount": "Checking the quantity and units…",
    }

    def __init__(self, display):
        self.display = display

    async def on_chain_start(self, serialized, inputs, *, name=None, **kwargs):
        if name in self.labels:
            self.display(self.labels[name])


class ChatSession:
    def __init__(self, *, local=False, strategy="section", rerank=False, provider="Groq", use_nemo=False, specs=None):
        retrieval = {"strategy": strategy, "rerank": rerank, "mcp_url": getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL)}
        if local:
            self.graph = build_graph(**retrieval)
        else:
            specs = specs or default_specs(provider)
            self.model_specs = specs
            models = build_model_options(*specs)
            rails = None
            if use_nemo:
                from extensions.nemo_adapter import NeMoCheck
                if any(spec.provider != "groq" for spec in specs):
                    raise ValueError("The NeMo UI option requires both roles on Groq.")
                rails = NeMoCheck(model_for(specs[1], "guardrail"))
            self.graph = build_graph(**models, rails=rails, **retrieval)
        self.config = {"configurable": {"thread_id": uuid4().hex}}
        self.runner = asyncio.Runner()
        self.close = finalize(self, self.runner.close)
        self.turns = []

    def ask(self, question, on_progress=None):
        question = question.strip()
        if not question:
            raise ValueError("Enter a cooking question.")
        config = dict(self.config)
        if on_progress:
            config["callbacks"] = [NodeProgress(on_progress)]
        result = self.runner.run(run_turn(self.graph, question, config))
        self.turns.append((question, result))
        return result
