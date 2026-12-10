"""Choose one provider and model per language role, independently of the judge."""
import json
from dataclasses import dataclass
from os import getenv

from langchain_groq import ChatGroq
from flavor_data.connectivity import offline_enabled

from .ollama_backend import OllamaBackend
from .routing import GROQ_MODEL, ROUTING_PROMPT, RouteDecision, create_groq_model, create_groq_router
from .streaming import create_streaming_answerer

STRICT_GROQ_MODELS = {GROQ_MODEL, "openai/gpt-oss-120b", "qwen/qwen3.8-27b"}
LIGHT_ROUTER = "allam-2-7b"
OLLAMA_PROFILES = {"lightweight": "qwen2.5:1.5b-instruct-q4_K_M",
                   "quality": "qwen3.5:4b-q4_K_M", "defense": "qwen3.5:9b-q4_K_M"}


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str

    @classmethod
    def parse(cls, text):
        provider, separator, model = text.partition(":")
        if provider not in {"groq", "ollama"} or not separator or not model.strip():
            raise ValueError("Use groq:<model> or ollama:<model>.")
        return cls(provider, model.strip())

    def __str__(self):
        return f"{self.provider}:{self.model}"


def default_specs(provider="Groq"):
    use_local = provider.lower() == "ollama"
    if use_local:
        model = OLLAMA_PROFILES.get(getenv("FLAVOR_OLLAMA_PROFILE", "quality"))
        if model is None:
            raise ValueError("Ollama profile must be lightweight, quality, or defense.")
        fallback = getenv("FLAVOR_OLLAMA_MODEL", model)
        return tuple(ModelSpec.parse(f"ollama:{getenv('FLAVOR_OLLAMA_' + role, fallback)}")
                     for role in ("ROUTER", "ANSWERER"))
    fallback = f"groq:{GROQ_MODEL}"
    return tuple(ModelSpec.parse(getenv("FLAVOR_" + role + "_MODEL", fallback)) for role in ("ROUTER", "ANSWERER"))


def cannot_use_cloud(specs):
    return offline_enabled() and any(s.provider == "groq" for s in specs)


def model_for(spec, role):
    baseline = create_groq_model()
    if spec.model == GROQ_MODEL:
        baseline.metadata = {"flavor_role": role, "flavor_mode": "strict structured response"}
        return baseline
    params = {"reasoning_effort": "low", "model_kwargs": {"include_reasoning": False}} if spec.model.startswith("openai/gpt-oss-") else {}
    return ChatGroq(api_key=baseline.groq_api_key, model=spec.model, temperature=0, timeout=20, max_retries=0,
                    metadata={"flavor_role": role, "flavor_mode":
                              "strict structured response" if spec.model in STRICT_GROQ_MODELS else "JSON + Pydantic"}, **params)


def build_model_options(router_spec, answerer_spec):
    if cannot_use_cloud((router_spec, answerer_spec)):
        raise ValueError("Offline mode requires local models for both roles.")
    if router_spec.provider == "ollama":
        router = OllamaBackend(router_spec.model).route
    else:
        routing_model = model_for(router_spec, "router")
        if router_spec.model in STRICT_GROQ_MODELS:
            router = create_groq_router(routing_model)
        else:
            classifier = routing_model.with_structured_output(RouteDecision, method="json_mode")

            async def router(question, selected_title):
                return await classifier.ainvoke([
                    ("system", ROUTING_PROMPT + "\nReturn a JSON object following this schema: "
                     + json.dumps(RouteDecision.model_json_schema())),
                    ("human", json.dumps({"question": question, "selected_recipe": selected_title}, ensure_ascii=False)),
                ])
    if answerer_spec.provider == "ollama":
        answerer = OllamaBackend(answerer_spec.model).answer
    else:
        answerer = create_streaming_answerer(model_for(answerer_spec, "answerer"),
                                             strict_fallback=answerer_spec.model in STRICT_GROQ_MODELS)
    return {"router": router, "answerer": answerer}
