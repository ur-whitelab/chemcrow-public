"""Visual theme helpers for the ChemCrow Streamlit front-end.

Everything here is pure presentation: CSS, colors, and logo loading.
No agent / backend logic lives in this module, so it can be imported even
when heavy backend dependencies (langchain, rdkit, ...) are unavailable.
"""

import base64
from pathlib import Path

# Repo-root assets directory (chemcrow/frontend/theme.py -> ../../assets)
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"

LOGO_LIGHT = ASSETS_DIR / "chemcrow_light_bold.png"
LOGO_DARK = ASSETS_DIR / "chemcrow_dark_bold.png"
LOGO_MARK = ASSETS_DIR / "chemcrow-logo.png"

# ChemCrow brand palette (dark, "lab at night" feel)
ACCENT = "#3ddc97"  # phosphor green
ACCENT_2 = "#58a6ff"  # steel blue
BG_DEEP = "#0b0f14"
BG_PANEL = "#11161d"
BORDER = "#232b36"
TEXT_DIM = "#8b98a9"


def logo_base64(path=LOGO_MARK):
    """Return a base64 data URI for a logo PNG, or None if unavailable."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


CUSTOM_CSS = f"""
<style>
/* ---------- global ---------- */
:root {{
    --cc-accent: {ACCENT};
    --cc-accent2: {ACCENT_2};
    --cc-border: {BORDER};
}}

.stApp {{
    background:
        radial-gradient(1200px 500px at 80% -10%, rgba(88, 166, 255, 0.10), transparent 60%),
        radial-gradient(900px 420px at 10% 110%, rgba(61, 220, 151, 0.08), transparent 60%);
}}

/* ---------- brand header ---------- */
.cc-hero {{
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1.2rem;
    border: 1px solid var(--cc-border);
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(61,220,151,0.07), rgba(88,166,255,0.07));
}}
.cc-hero img {{
    height: 54px;
    width: auto;
    filter: drop-shadow(0 0 14px rgba(61, 220, 151, 0.35));
}}
.cc-hero h1 {{
    margin: 0;
    font-size: 1.7rem;
    letter-spacing: 0.02em;
}}
.cc-hero p {{
    margin: 0.15rem 0 0 0;
    color: {TEXT_DIM};
    font-size: 0.9rem;
}}

/* ---------- chat messages ---------- */
[data-testid="stChatMessage"] {{
    border: 1px solid var(--cc-border);
    border-radius: 14px;
    padding: 0.6rem 0.9rem;
    margin-bottom: 0.6rem;
    background: rgba(17, 22, 29, 0.65);
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {{
    border-left: 3px solid var(--cc-accent);
}}
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {{
    border-left: 3px solid var(--cc-accent2);
}}

/* ---------- tool trace (status/expanders) ---------- */
[data-testid="stExpander"] {{
    border: 1px dashed var(--cc-border) !important;
    border-radius: 12px !important;
}}
[data-testid="stStatusWidget"] {{
    border-radius: 12px !important;
}}

/* ---------- example prompt chips ---------- */
.cc-chip button {{
    border: 1px solid var(--cc-border) !important;
    border-radius: 999px !important;
    background: rgba(88, 166, 255, 0.06) !important;
    transition: all 0.15s ease-in-out;
}}
.cc-chip button:hover {{
    border-color: var(--cc-accent) !important;
    box-shadow: 0 0 12px rgba(61, 220, 151, 0.25);
    transform: translateY(-1px);
}}

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] {{
    border-right: 1px solid var(--cc-border);
}}
section[data-testid="stSidebar"] img {{
    filter: drop-shadow(0 0 10px rgba(88, 166, 255, 0.3));
}}

/* ---------- footer ---------- */
.cc-footer {{
    margin-top: 2rem;
    padding-top: 0.8rem;
    border-top: 1px solid var(--cc-border);
    color: {TEXT_DIM};
    font-size: 0.78rem;
    text-align: center;
}}

/* SMILES / code chips inside answers */
code {{
    background: rgba(61, 220, 151, 0.10) !important;
    color: var(--cc-accent) !important;
    border-radius: 6px;
    padding: 0.1rem 0.35rem;
}}
</style>
"""
