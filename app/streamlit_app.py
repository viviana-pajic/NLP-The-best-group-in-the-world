"""Launch from the repository root with python -m streamlit run app/streamlit_app.py."""
import json
import sys
from os import getenv
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.model_config import LIGHT_ROUTER, ModelSpec, default_specs
from agent.routing import GROQ_MODEL
from app.session import ChatSession
from flavor_data.neo4j_graph import graph_configured


def reset():
    session = st.session_state.pop("chat", None)
    if session:
        session.close()


@st.cache_data
def publisher_links():
    links = {}
    for filename in ("pakistani_recipe_sources.json", "argentinian_recipe_sources.json"):
        ledger = json.loads((ROOT / "docs" / filename).read_text(encoding="utf-8"))
        for item in ledger["recipes"]:
            links[item.get("id") or item["recipe_id"]] = item.get("url") or item["source_url"]
    return links


def inspector(result):
    with st.expander("Inspect this turn"):
        st.caption(f"Route · {result['route']}   /   Action · {result['action']}")
        usage = result["telemetry"]
        a, b, c = st.columns(3)
        a.metric("Turn latency", f"{usage['latency_ms']:,.0f} ms")
        b.metric("Model calls", usage.get("model_call_count", usage["groq_calls"]))
        ttft = usage.get("ttft_ms")
        calls = result.get("model_calls", [])
        c.metric("First model content", ("Unavailable" if calls else "Not applicable") if ttft is None else f"{ttft:,.0f} ms")
        st.caption("Streaming timing starts at the model invocation and ends at the first content delta. The chat displays the validated answer after completion.")
        if stages := result.get("graph_stages"):
            st.caption(" → ".join(stages))
        if guardrail := result.get("guardrail"):
            st.caption(f"Safety check · {guardrail}")
        if outcome := result.get("generation_outcome"):
            st.caption(f"Answer outcome · {outcome}")
        for call in calls:
            stage = call.get("stage") or "Structured call"
            st.caption(f"{stage} · {call['provider']} · {call.get('model') or 'model unavailable'} · {call['mode']} · {call['latency_ms']:,.0f} ms")
            prompt = call["prompt_tokens"]
            completion = call["completion_tokens"]
            st.caption(f"Call tokens · {prompt if prompt is not None else 'unavailable'} input / "
                       f"{completion if completion is not None else 'unavailable'} output")
            if call.get("error"):
                st.caption(f"Call status · {call['error']}")
            if call.get("tokens_per_second") is not None:
                st.caption(f"Local generation · {call['tokens_per_second']:,.1f} tokens/s")
        for label, key in [("Prompt tokens", "prompt_tokens"), ("Completion tokens", "completion_tokens")]:
            value = usage[key]
            st.write(f"{label} · {value if value is not None else 'Unavailable'}")
        prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
        st.write(f"Total tokens · {prompt + completion if prompt is not None and completion is not None else 'Unavailable'}")
        if components := result.get("component_ms"):
            st.caption(" · ".join(f"{name.title()} {ms:,.1f} ms" for name, ms in components.items()))
        if result.get("selected_recipe_title"):
            st.write(f"Batch · {result['selected_recipe_title']} · {result['selected_recipe_servings']:g} servings")
        if result.get("pending_request"):
            st.write("Awaiting · " + result["pending_request"]["detail"])
        if error := result.get("model_error"):
            st.caption(f"Model {error['stage']} · {error['type']}")
            if error["status"] == 429:
                st.info("Groq's rate limit was reached. Wait before retrying this question.")
            elif error["status"] in (401, 403):
                st.info("Check the Groq credential and its access to the configured model.")
        passages = result.get("generation_chunks", [])
        for i, hit in enumerate(result["retrieved_chunks"], 1):
            st.markdown(f"**{i}. {hit['title']}** · {hit['section']}")
            stage = "cross-encoder" if hit.get("reranked") else "vector"
            st.caption(f"{hit['strategy']} · {stage} score {hit['score']:.3f} · "
                       + ("supplied to generator" if hit in passages else "retrieved only"))
            st.text(hit["text"])
        if result.get("tool_name"):
            st.write("MCP tool · " + result["tool_name"])
            st.caption("Arguments")
            st.json(result["tool_arguments"])
            if result["tool_result"] is not None:
                if result["tool_name"] == "scale_recipe" and result.get("selected_recipe_adaptation"):
                    st.caption("The tool scaled the original recipe. The chat shows the dairy-free adaptation.")
                st.caption("Result")
                st.json(result["tool_result"], expanded=False)
            elif result.get("generation_outcome") != "guardrail blocked":
                st.warning("Tool unavailable. Start the server with python -m mcp_server.server and retry.")


st.set_page_config(page_title="Flavor Chef", page_icon="🥣", layout="centered")
st.markdown("<style>h1 {font-family:Georgia,serif;color:#874a2e;letter-spacing:-.04em} "
            "[data-testid=stChatMessage]{border-radius:1rem}</style>", unsafe_allow_html=True)
st.title("Flavor Chef")
with st.sidebar:
    st.header("Your kitchen")
    offline = getenv("FLAVOR_OFFLINE", "").casefold() in {"1", "true"}
    provider = st.selectbox("Model provider", ("Ollama",) if offline else ("Groq", "Ollama", "Custom"), on_change=reset)
    local = st.toggle("Local rule mode", key="local_mode", on_change=reset,
                      help="Runs deterministic routes and tools. Grounded AI answers require Groq.")
    specs_input = None
    if local:
        st.caption("Deterministic routes · no language model")
    elif provider == "Custom":
        specs_input = (
            st.text_input("Router", f"groq:{LIGHT_ROUTER}", on_change=reset),
            st.text_input("Answerer", f"groq:{GROQ_MODEL}", on_change=reset),
        )
    elif offline:
        st.caption("Offline model mode · Ollama on loopback")
    use_nemo = st.checkbox("NeMo safety rails", disabled=local or provider != "Groq", on_change=reset)
    with st.expander("Retrieval settings"):
        strategy = st.selectbox("Chunking", ("section", "fixed"), on_change=reset)
        rerank = st.checkbox("Cross-encoder reranking", on_change=reset)
        st.caption("Changes start a new conversation and apply to recipe search.")
    st.button("New conversation", on_click=reset)
    st.caption("For pantry search, scaling and conversions, run the local MCP server.")
    st.caption("Neo4j configured" if graph_configured() else "Neo4j is optional and is currently unconfigured.")
if "chat" not in st.session_state:
    try:
        specs = tuple(ModelSpec.parse(s) for s in specs_input) if specs_input and not local else None
        st.session_state.chat = ChatSession(local=local, strategy=strategy, rerank=rerank, provider=provider,
                                            use_nemo=use_nemo, specs=specs)
    except (ValueError, ImportError) as exc:
        if use_nemo:
            st.warning(f"NeMo setup unavailable ({type(exc).__name__}). Check the optional dependency or disable the rails.")
        st.info("Check the selected provider settings, or choose Local rule mode in the sidebar.")
        st.stop()
session = st.session_state.chat
if not local:
    for role, spec in zip(("Router", "Answerer"), session.model_specs):
        st.sidebar.caption(f"{role} · {spec}")
if not (ROOT / "chroma_db" / "chroma.sqlite3").exists():
    st.warning("Recipe search needs a local index. Run python build_index.py in the project folder.")
if session.turns and session.turns[-1][1].get("selected_recipe_title"):
    last = session.turns[-1][1]
    st.sidebar.write(f"Current batch · {last['selected_recipe_title']} · {last['selected_recipe_servings']:g} servings")

example = None
if not session.turns:
    st.write("Find a dish, adapt a recipe or scale the ingredients for your table.")
    for label, query in [
        ("List all recipes", "List all the recipes you have."),
        ("Cook from my pantry", "What can I cook in 25 minutes with tomatoes, cucumber, onion and lemon?"),
        ("Scale a recipe", "Scale Chapati to 10 servings."),
        ("Plan a flour substitution", "Substitution plan for atta flour in Chapati"),
        ("Convert a measure", "Convert 750 ml to liters."),
    ]:
        if st.button(label):
            example = query
    if graph_configured() and st.button("Explore substitution evidence"):
        example = "Graph substitutions for Chapati"

for question, result in session.turns:
    st.chat_message("user").write(question)
    with st.chat_message("assistant"):
        st.write(result["answer"])
        if result.get("generation_outcome") == "saved substitution fallback":
            st.caption("Saved substitution evidence")
        if not result.get("unresolved_recipe") and (
            result["route"] == "retrieval" or (result.get("tool_name") == "scale_recipe" and result.get("tool_result"))
        ):
            if url := publisher_links().get(result.get("selected_recipe_id")):
                st.markdown(f"[Adapted recipe source]({url})")
        inspector(result)

question = st.chat_input("Ask about a dish, ingredient or serving size", max_chars=4000) or example
if question:
    if not question.strip():
        st.info("Enter a cooking question.")
    else:
        st.chat_message("user").write(question)
        try:
            with st.status("Reading your request…", expanded=False) as status:
                session.ask(question, on_progress=lambda label: status.update(label=label))
                status.update(label="Turn complete", state="complete")
        except Exception as exc:
            st.error(f"The turn could not finish ({type(exc).__name__}). Check the index, MCP server and Groq connection, then retry.")
        else:
            st.rerun()
