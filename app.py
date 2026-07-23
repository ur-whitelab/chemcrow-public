"""ChemCrow — Streamlit front-end.

Run with:

    streamlit run app.py

The UI is designed to degrade gracefully: if the agent backend
(langchain / rdkit / API keys / tool services) is unavailable, the page
still renders and explains what is missing instead of crashing.
"""

import importlib
import importlib.util
import os
from pathlib import Path

import streamlit as st

# Load the pure-presentation theme module directly from its file, so that
# importing it does NOT trigger chemcrow/__init__.py (which eagerly pulls in
# heavy backend deps like langchain/rdkit and would crash the UI when they
# are missing).
_theme_spec = importlib.util.spec_from_file_location(
    "chemcrow_frontend_theme",
    Path(__file__).parent / "chemcrow" / "frontend" / "theme.py",
)
_theme = importlib.util.module_from_spec(_theme_spec)
_theme_spec.loader.exec_module(_theme)

CUSTOM_CSS = _theme.CUSTOM_CSS
LOGO_LIGHT = _theme.LOGO_LIGHT
LOGO_MARK = _theme.LOGO_MARK
logo_base64 = _theme.logo_base64

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
_favicon = None
try:  # logo as favicon; fall back to an emoji if PIL/asset is unavailable
    from PIL import Image

    if LOGO_MARK.exists():
        _favicon = Image.open(LOGO_MARK)
except Exception:  # pragma: no cover - cosmetic only
    _favicon = None

st.set_page_config(
    page_title="ChemCrow · AI Chemistry Agent",
    page_icon=_favicon if _favicon is not None else "🧪",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "ChemCrow — an LLM agent augmented with chemistry tools.\n\n"
            "Paper: https://arxiv.org/abs/2304.05376"
        ),
    },
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Backend availability probe (no heavy imports at module level)
# ---------------------------------------------------------------------------
MODEL_CHOICES = [
    "gpt-4-0613",
    "gpt-4",
    "gpt-3.5-turbo-0613",
    "gpt-3.5-turbo",
    "gpt-3.5-turbo-16k",
]

EXAMPLE_PROMPTS = [
    "What is the molecular weight of tylenol?",
    "Convert caffeine to SMILES and show me the molecule.",
    "Is ibuprofen a controlled chemical?",
    "Suggest a retrosynthesis for aspirin.",
    "Find papers about metal-organic frameworks for CO2 capture.",
]


def _probe_backend():
    """Return (ok: bool, missing: list[str]) without importing heavy modules."""
    missing = []
    for mod in ("langchain", "rdkit", "rmrkl", "dotenv"):
        try:
            importlib.import_module(mod)
        except Exception:
            missing.append(mod)
    ok = not missing and bool(os.getenv("OPENAI_API_KEY"))
    return ok, missing


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
st.session_state.setdefault("messages", [])  # [{role, content}]
st.session_state.setdefault("agent", None)
st.session_state.setdefault("agent_key", None)  # config fingerprint

# ---------------------------------------------------------------------------
# Sidebar — configuration
# ---------------------------------------------------------------------------
with st.sidebar:
    _logo = logo_base64(LOGO_LIGHT)
    if _logo:
        st.image(_logo, width="stretch")
    st.header("⚙️ Configuration")

    openai_key = st.text_input(
        "OpenAI API key",
        type="password",
        value=os.getenv("OPENAI_API_KEY", ""),
        help="Stored only in this session. You can also export OPENAI_API_KEY.",
    )
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    model = st.selectbox("Agent model", MODEL_CHOICES, index=0)
    tools_model = st.selectbox(
        "Tools model (cheaper is fine)", MODEL_CHOICES, index=2
    )
    temperature = st.slider("Temperature", 0.0, 1.0, 0.1, 0.05)
    max_iterations = st.slider("Max agent iterations", 5, 60, 40, 5)
    show_traces = st.toggle("Show tool-call traces", value=True)

    with st.expander("Optional service keys"):
        serp = st.text_input("SERP_API_KEY", type="password")
        rxn4chem = st.text_input("RXN4CHEM_API_KEY", type="password")
        chemspace = st.text_input("CHEMSPACE_API_KEY", type="password")
        local_rxn = st.toggle(
            "Use local reaction services (Docker)",
            value=False,
            help=(
                "Use self-hosted reaction tools instead of the IBM RXN "
                "cloud. Requires the local containers to be running:\n"
                "`docker run -d -p 8051:5000 doncamilom/rxnpred:latest`\n"
                "`docker run -d -p 8052:5000 doncamilom/retrosynthesis:latest`"
            ),
        )

    if st.button("🧹 Clear conversation", width="stretch"):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption(
        "Built on the [ChemCrow](https://arxiv.org/abs/2304.05376) agent — "
        "LLM reasoning augmented with RDKit, PubChem, reaction and "
        "literature tools."
    )

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
_hero_logo = logo_base64(LOGO_LIGHT)
_hero_img = f'<img src="{_hero_logo}" alt="ChemCrow logo"/>' if _hero_logo else ""
st.markdown(
    f"""
    <div class="cc-hero">
        {_hero_img}
        <div>
            <h1>ChemCrow</h1>
            <p>An AI agent that reasons about chemistry with real tools —
            molecules, reactions, safety &amp; literature.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Backend status + lazy agent construction
# ---------------------------------------------------------------------------
backend_ok, missing_mods = _probe_backend()
agent_error = None

if not backend_ok:
    if missing_mods:
        st.warning(
            "⚠️ **Backend dependencies not installed:** "
            + ", ".join(f"`{m}`" for m in missing_mods)
            + ". The UI is running in **preview mode** — install the full "
            "package (`pip install .`) to enable the agent.",
            icon="🧩",
        )
    elif not os.getenv("OPENAI_API_KEY"):
        st.warning(
            "⚠️ **No OpenAI API key configured.** Add one in the sidebar "
            "(or `export OPENAI_API_KEY=...`) to start asking questions. "
            "The interface below remains fully browsable.",
            icon="🔑",
        )
else:
    fingerprint = (model, tools_model, temperature, max_iterations, local_rxn)
    if st.session_state.agent_key != fingerprint:
        st.session_state.agent = None  # config changed -> rebuild lazily
        st.session_state.agent_key = fingerprint

# ---------------------------------------------------------------------------
# Chat history
# ---------------------------------------------------------------------------
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Example prompts (shown when the conversation is empty)
# ---------------------------------------------------------------------------
pending_prompt = None
if not st.session_state.messages:
    st.markdown("##### 💡 Try an example")
    cols = st.columns(len(EXAMPLE_PROMPTS))
    st.markdown('<div class="cc-chip">', unsafe_allow_html=True)
    for col, prompt in zip(cols, EXAMPLE_PROMPTS):
        with col:
            if st.button(prompt, key=f"ex_{prompt}", width="stretch"):
                pending_prompt = prompt
    st.markdown("</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Chat input & agent execution
# ---------------------------------------------------------------------------
user_prompt = st.chat_input(
    "Ask a chemistry question…" if backend_ok else "Configure backend to chat",
    disabled=not backend_ok,
)
prompt = user_prompt or pending_prompt

if prompt and not backend_ok:
    st.info("This is a UI preview — the agent backend is not available yet.")

if prompt and backend_ok:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        answer_ph = st.empty()
        try:
            if st.session_state.agent is None:
                with st.status("🧪 Initializing ChemCrow agent…", expanded=True) as s:
                    from chemcrow.agents import ChemCrow

                    api_keys = {
                        "SERP_API_KEY": serp or None,
                        "RXN4CHEM_API_KEY": rxn4chem or None,
                        "CHEMSPACE_API_KEY": chemspace or None,
                    }
                    st.session_state.agent = ChemCrow(
                        model=model,
                        tools_model=tools_model,
                        temp=temperature,
                        max_iterations=max_iterations,
                        verbose=True,
                        streaming=True,
                        openai_api_key=openai_key,
                        api_keys={k: v for k, v in api_keys.items() if v},
                        local_rxn=local_rxn,
                    )
                    s.update(label="✅ Agent ready", state="complete", expanded=False)

            if show_traces:
                from chemcrow.frontend.streamlit_callback_handler import (
                    StreamlitCallbackHandlerChem,
                )

                handler = StreamlitCallbackHandlerChem(
                    st.container(),
                    max_thought_containers=6,
                    expand_new_thoughts=True,
                    collapse_completed_thoughts=True,
                )
                response = st.session_state.agent.agent_executor(
                    {"input": prompt}, callbacks=[handler]
                )
                answer = response["output"]
            else:
                with st.spinner("🧪 ChemCrow is thinking…"):
                    answer = st.session_state.agent.run(prompt)

            answer_ph.markdown(answer, unsafe_allow_html=True)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
        except Exception as exc:  # never let the UI crash on agent errors
            agent_error = exc
            answer_ph.error(
                f"⚠️ The agent run failed: `{type(exc).__name__}: {exc}`\n\n"
                "Check your API keys, model choice, and network access, "
                "then try again."
            )

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="cc-footer">ChemCrow · Augmenting large-language models '
    "with chemistry tools · "
    '<a href="https://arxiv.org/abs/2304.05376">arXiv:2304.05376</a></div>',
    unsafe_allow_html=True,
)
