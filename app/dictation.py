"""Mount optional browser dictation next to the native Streamlit chat input."""
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).with_name("dictation")
MAX_DRAFT_CHARS = 4000


def available():
    return hasattr(st, "bottom") and hasattr(st.components, "v2")


@st.cache_resource
def component():
    return st.components.v2.component(
        "flavor_dictation",
        html=(ASSETS / "controls.html").read_text(encoding="utf-8"),
        css=(ASSETS / "controls.css").read_text(encoding="utf-8"),
        js=(ASSETS / "recognition.js").read_text(encoding="utf-8"),
    )


def render(thread_id, composer_key):
    event = component()(
        key=f"dictation_{thread_id}",
        data={"composerKey": composer_key, "maxLength": MAX_DRAFT_CHARS},
        on_draft_change=lambda: None,
    )
    if isinstance(event.draft, str) and event.draft.strip():
        st.session_state[composer_key] = event.draft[:MAX_DRAFT_CHARS]
