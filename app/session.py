"""Per-chat graph, checkpoint thread and event loop for Streamlit reruns."""
import asyncio
from os import getenv
from uuid import uuid4
from weakref import finalize

from langchain_core.callbacks import AsyncCallbackHandler

from agent.graph import DEFAULT_MCP_URL, build_graph
from agent.model_config import build_model_options, default_specs
from agent.telemetry import run_turn


class NodeProgress(AsyncCallbackHandler):
    labels = {
        "plan_request": "Reading your request…",
        "retrieve_recipe": "Searching recipes…",
        "answer_retrieval": "Preparing the recipe answer…",
        "show_recipe_steps": "Reading the saved instructions…",
        "scale_selected_recipe": "Checking the batch and serving count…",
        "suggest_pantry_recipes": "Checking pantry ingredients…",
        "convert_amount": "Checking the quantity and units…",
        "external_discovery": "Looking for published recipes…",
        "culinary_knowledge": "Checking culinary references…",
        "show_substitution_evidence": "Checking ingredient alternatives…",
    }

    def __init__(self, display):
        self.display = display

    async def on_chain_start(self, serialized, inputs, *, name=None, **kwargs):
        if name in self.labels:
            self.display(self.labels[name])


class ChatSession:
    def __init__(self, *, local=False, strategy="section", rerank=False, provider="Groq", use_nemo=False, specs=None):
        retrieval = {"strategy": strategy, "rerank": rerank, "mcp_url": getenv("FLAVOR_MCP_URL", DEFAULT_MCP_URL)}
        self.nemo_error = None
        if use_nemo:
            try:
                from extensions.nemo_adapter import NeMoCheck
                from langchain_core.language_models.fake_chat_models import FakeListChatModel
                retrieval["rails"] = NeMoCheck(FakeListChatModel(responses=[]))
            except Exception as exc:
                # The graph still applies the built-in safety checks.
                self.nemo_error = type(exc).__name__
        if local:
            self.graph = build_graph(**retrieval)
        else:
            specs = specs or default_specs(provider)
            self.model_specs = specs
            models = build_model_options(*specs)
            self.graph = build_graph(**models, **retrieval)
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
