"""Launch from the repository root with python -m streamlit run app/streamlit_app.py."""
import json
import sys
from os import getenv
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.model_config import ModelSpec
from agent.routing import GROQ_MODEL
from app import dictation
from app.presentation import render_turn
from app.session import ChatSession
from extensions.nemo_adapter import nemo_available
from flavor_data.connectivity import offline_enabled
from flavor_data.neo4j_graph import graph_configured
from mcp_server.scaling import scale_recipe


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
        if result.get("selected_recipe_adaptation") and not result.get("unresolved_recipe"):
            canonical = scale_recipe(result["selected_recipe_id"], result["selected_recipe_servings"])
            original = {(row["name"], row["unit"]): row["quantity"] for row in canonical["ingredients"]}
            adapted = {(row["name"], row["unit"]): row["quantity"] for row in result["selected_recipe_ingredients"]}
            differences = [{"Ingredient": name, "Original": f"{original[name, unit]:g} {unit}" if (name, unit) in original else "—",
                            "Adapted": f"{adapted[name, unit]:g} {unit}" if (name, unit) in adapted else "—"}
                           for name, unit in sorted(original.keys() | adapted.keys())
                           if original.get((name, unit)) != adapted.get((name, unit))]
            if differences:
                st.caption("Ingredient changes at the current serving count")
                st.table(differences)
        if result.get("pending_request"):
            st.write("Awaiting · " + result["pending_request"]["detail"])
        if error := result.get("model_error"):
            st.caption(f"Model {error['stage']} · {error['type']}")
            if error["status"] == 429:
                st.info("Groq's rate limit was reached. Wait before retrying this question.")
            elif error["status"] in (401, 403):
                st.info("Check the Groq credential and its access to the configured model.")
        if objectives := result.get("objectives"):
            st.write("Objectives")
            for item in objectives:
                st.text(f"{item['objective']} · {item['status']}")
        if result["action"] == "discover_recipes":
            st.caption("Catalog filters")
            st.json(result.get("catalog_filters") or {}, expanded=False)
        if evidence := result.get("evidence_check"):
            st.write("Evidence checks")
            st.json(evidence, expanded=False)
        if record := result.get("external_retrieval"):
            provider = record.get("provider") or "unavailable"
            st.caption(f"External provider · {provider} · {record['status']}")
            for attempt in record.get("attempts", []):
                if attempt.get("ms") is not None:
                    suffix = " (cached)" if attempt.get("cache_hit") else ""
                    credits = attempt.get("credits")
                    cost = f" · {credits:g} credits" if credits is not None else ""
                    st.caption(f"{attempt['provider']} {attempt['operation']} · {attempt['ms']:g} ms{suffix}{cost}")
                elif attempt.get("error"):
                    st.caption(f"{attempt['provider']} {attempt['operation']} · {attempt['error']}")
            if sources := record.get("sources"):
                st.json(sources, expanded=False)
            if fallback := record.get("fallback"):
                st.caption(f"Fallback · {fallback if isinstance(fallback, str) else provider}")
        passages = result.get("generation_chunks", [])
        if result["action"] == "culinary_knowledge":
            for passage in passages:
                st.caption("Local reference" if passage["section"] != "Web search excerpt" else "External search evidence")
                st.markdown(f"[{passage['title']}]({passage['source']})")
                st.text(passage["text"])
        for i, hit in enumerate(result["retrieved_chunks"], 1):
            st.markdown(f"**{i}. {hit['title']}** · {hit['section']}")
            stage = "cross-encoder" if hit.get("reranked") else "vector"
            st.caption(f"{hit['strategy']} · {stage} score {hit['score']:.3f} · "
                       + ("supplied to generator" if hit in passages else "retrieved only"))
            st.text(hit["text"])
        tool_calls = result.get("tool_calls") or ([result] if result.get("tool_name") else [])
        for tool in tool_calls:
            st.write("MCP tool · " + tool["tool_name"])
            if tool.get("tool_latency_ms") is not None:
                st.caption(f"Tool round trip · {tool['tool_latency_ms']:,.1f} ms")
            st.caption("Arguments")
            st.json(tool["tool_arguments"], expanded=False)
            if tool["tool_result"] is not None:
                if tool["tool_name"] == "scale_recipe" and result.get("selected_recipe_adaptation"):
                    st.caption("The tool scaled the original recipe. The chat shows the adaptation.")
                st.caption("Result")
                st.json(tool["tool_result"], expanded=False)
            if tool.get("tool_error"):
                st.caption(f"Tool status · {tool['tool_error']}")
            if tool.get("fallback"):
                st.caption(f"Fallback · {tool['fallback']}")



def new_chat():
    st.session_state.pop("chat", None)


def update_settings():
    settings = st.session_state.settings
    for key in settings:
        if f"control_{key}" in st.session_state:
            settings[key] = st.session_state[f"control_{key}"]
    new_chat()


def restore_chat(thread):
    st.session_state.chat = st.session_state.history[thread]


def control(widget, label, name, **options):
    return widget(label, key=f"control_{name}", on_change=update_settings, **options)


def assistant_message(result, developer):
    with st.chat_message("assistant", avatar=":material/skillet:"):
        publisher = None
        if (not result.get("unresolved_recipe") and result["action"] != "culinary_knowledge"
                and result.get("generation_outcome") != "guardrail blocked") and (
            result["route"] == "retrieval" or (result.get("tool_name") == "scale_recipe" and result.get("tool_result"))
        ):
            publisher = publisher_links().get(result.get("selected_recipe_id"))
        render_turn(result, publisher)
        if developer:
            inspector(result)


st.set_page_config(page_title="Flavor Chef", page_icon="🥣", layout="centered", initial_sidebar_state="auto")
st.html(f"<style>{(ROOT / 'app' / 'flavor_ui.css').read_text(encoding='utf-8')}</style>")
offline = offline_enabled()
providers = ("Ollama",) if offline else ("Groq", "Ollama", "Custom")
groq_spec = f"groq:{GROQ_MODEL}"
st.session_state.setdefault("history", {})
settings = st.session_state.setdefault("settings", {
    "provider": providers[0], "local": False, "router": groq_spec,
    "answerer": groq_spec, "nemo": False, "strategy": "section", "rerank": False,
})
with st.sidebar:
    st.markdown("## :material/skillet: Flavor Chef")
    st.button("New conversation", icon=":material/add:", on_click=new_chat, width="stretch", type="primary")
    active = st.session_state.get("chat")
    if st.session_state.history:
        st.caption("Conversations in this session")
        for thread, saved in reversed(st.session_state.history.items()):
            label = " ".join(saved.turns[0][0].split())
            st.button(label[:40] + ("…" if len(label) > 40 else ""), key=f"history_{thread}",
                      icon=":material/chat:" if saved is not active else ":material/chat_bubble:",
                      on_click=restore_chat, args=(thread,), width="stretch", help=label)
    st.divider()
    developer = st.toggle("Developer mode", key="developer_mode", help="Inspect evidence, tools, models and safety checks.")
    if developer:
        control(st.selectbox, "Model provider", "provider", options=providers, index=providers.index(settings["provider"]))
        if offline:
            st.caption("Strict offline mode. To use Groq or Custom, restart Streamlit with `FLAVOR_OFFLINE=0`.")
        control(st.toggle, "Local rule mode", "local", value=settings["local"],
                help="Runs saved recipes and tools without a language model.")
        if settings["provider"] == "Custom" and not settings["local"]:
            st.caption("Set each role with `groq:<model>` or `ollama:<tag>`.")
            control(st.text_input, "Router", "router", value=settings["router"],
                    help="Chooses whether to search, run a tool, or reply.")
            control(st.text_input, "Answerer", "answerer", value=settings["answerer"],
                    help="Writes the reply using the retrieved evidence.")
        has_nemo = nemo_available()
        control(st.checkbox, "NeMo safety rails", "nemo", disabled=not has_nemo, value=settings["nemo"])
        if not has_nemo:
            st.caption("NeMo unavailable. Baseline culinary safety checks are active.")
        if not offline:
            st.caption("Online · external recipes " +
                       ("enabled" if getenv("FLAVOR_EXTERNAL_RECIPES") == "1" else "disabled"))
        st.caption("Neo4j configured" if graph_configured() else "Neo4j unconfigured")
        with st.expander("Retrieval settings"):
            control(st.selectbox, "Chunking", "strategy", options=("section", "fixed"),
                    index=int(settings["strategy"] == "fixed"))
            control(st.checkbox, "Cross-encoder reranking", "rerank", value=settings["rerank"])
            st.caption("Settings changes start a new conversation.")

if "chat" not in st.session_state:
    options = dict(strategy=settings["strategy"], rerank=settings["rerank"], use_nemo=settings["nemo"])
    try:
        specs = tuple(ModelSpec.parse(settings[key]) for key in ("router", "answerer")) if (
            settings["provider"] == "Custom" and not settings["local"]) else None
        session = ChatSession(local=settings["local"], provider=settings["provider"], specs=specs, **options)
    except (ValueError, ImportError, RuntimeError) as exc:
        session = ChatSession(local=True, **options)
        session.model_setup_issue = type(exc).__name__
    st.session_state.chat = session
session = st.session_state.chat
if developer:
    for role, spec in zip(("Router", "Answerer"), getattr(session, "model_specs", ())):
        st.sidebar.caption(f"{role} · {spec}")
    if session.nemo_error:
        st.sidebar.caption(f"NeMo setup · {session.nemo_error}. Baseline checks active.")
    if issue := getattr(session, "model_setup_issue", None):
        st.sidebar.caption(f"Model setup · {issue}")
    if session.turns and (title := session.turns[-1][1].get("selected_recipe_title")):
        last = session.turns[-1][1]
        label = "Last confirmed batch" if last.get("unresolved_recipe") else "Current batch"
        st.sidebar.caption(f"{label} · {title} · {last['selected_recipe_servings']:g} servings")
if getattr(session, "model_setup_issue", None):
    st.info("Saved recipes and tools are available. The language model is unavailable.")
if not (ROOT / "chroma_db" / "chroma.sqlite3").exists():
    st.warning("Recipe search needs a local index. Run python build_index.py in the project folder.")

example = None
if not session.turns:
    st.html('<div class="flavor-hero"><div class="flavor-icon" aria-hidden="true">♨</div>'
            '<p class="flavor-name">Flavor Chef</p><h1>What are we cooking today?</h1>'
            '<p>Find a recipe, use what you have, or cook with more confidence.</p></div>')
    with st.container(key="starters"):
        for pair in (
            (("Cook from my pantry", "What can I cook in 25 minutes with tomatoes, cucumber, onion and lemon?", "kitchen"),
             ("Find a recipe", "Show me the ingredients and steps for Chicken Karahi.", "menu_book")),
            (("Adapt a dish", "How can I make Sweet Lassi dairy-free?", "eco"),
             ("Learn a cooking skill", "When should I use baking soda instead of baking powder?", "school")),
            (("List all recipes", "List all the recipes you have.", "list_alt"),
             ("Scale a recipe", "Scale Chapati to 10 servings.", "scale")),
        ):
            for column, (label, query, icon) in zip(st.columns(2), pair):
                if column.button(label, icon=f":material/{icon}:", width="stretch"):
                    example = query
    if developer and graph_configured() and st.button("Explore substitution evidence"):
        example = "Graph substitutions for Chapati"

for question, result in session.turns:
    st.chat_message("user").markdown(question)
    assistant_message(result, developer)

thread = session.config["configurable"]["thread_id"]
composer_key = f"flavor_composer_{thread}"
composer_options = dict(key=composer_key, max_chars=dictation.MAX_DRAFT_CHARS)
placeholder = "Ask about a recipe, ingredient or serving size"
if not offline and dictation.available():
    with st.bottom:
        dictation.render(thread, composer_key)
        question = st.chat_input(placeholder, **composer_options)
else:
    question = st.chat_input(placeholder, **composer_options)
question = question or example
if question:
    if not question.strip():
        st.info("Enter a cooking question.")
    else:
        st.chat_message("user").markdown(question)
        try:
            with st.status("Reading your request…", expanded=False) as status:
                session.ask(question, on_progress=lambda label: status.update(label=label))
                status.update(label="Ready", state="complete")
        except Exception as exc:
            st.error("I couldn’t finish that request. Please try again.")
            if developer:
                st.caption(type(exc).__name__)
        else:
            st.session_state.history[session.config["configurable"]["thread_id"]] = session
            st.rerun()
