"""app/streamlit_app.py — the web app. UI only: every decision is made by a function in core/.

Page flow:  login -> workspace picker -> sidebar pages
    Datasets   upload, browse, delete
    Prepare    join tables -> confirm columns -> fill missing values -> save a prepared dataset
    Diagnostics  what the data looks like (plain-language verdicts, or the technical view)
    Models     pick models, run the backtest, read the leaderboard
    Forecast   chart, what-if scenario, downloads
    Ask AI     chat with the assistant (saved per workspace)
    History    who did what      Members   people, roles, export (owners)
Streamlit reruns this whole script on every click, so anything slow is cached and everything that must
survive a click lives in st.session_state (S below).
"""
from __future__ import annotations

import dataclasses
import hashlib
import html
import json
import logging
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))      # so `core` imports work when run from anywhere
from core import (auth, backtest, chat, diagnostics, forecast, ingest, llm, models, pipeline, report, storage, store,
                  workspace)

st.set_page_config(page_title="ForeSightTS", page_icon="📈", layout="wide",
                   initial_sidebar_state="expanded")
S = st.session_state
EXPECTED_ERRORS = (PermissionError, LookupError, ValueError, storage.StorageError, llm.LLMError, auth.AuthError,
                   ingest.NeedsUserInput)
FREQ_CHOICES = ["D", "h", "W-SUN", "W-MON", "MS", "ME", "QS"]
MASE_HELP = "MASE: lower is better. 1.0 means 'as good as repeating last season'; 0.7 means 30% fewer errors."

# ======================================================================================= look and feel
# Design system from the Stitch export (foresightts_intelligence/DESIGN.md). Colour psychology:
#   teal   #0E9384  primary: trust, calm, growth  -> navigation, primary actions, forecast lines
#   navy   #14213D  text: authority, readability  -> titles and numbers (never pure black)
#   slate  #5A6A85  support text                   -> captions, axes, metadata
#   yellow #FFC24B  the ONE highlight             -> winner model, active toggle, step numbers
#   green / amber / coral -> meaning only: healthy / watch / risk
#   pastel tiles (mint, sky, lavender, peach, rose) group facts calmly without shouting
TEAL, TEAL_DARK, NAVY, SLATE, YELLOW = "#0E9384", "#0B7C6F", "#14213D", "#5A6A85", "#FFC24B"
PALETTE = ["#0E9384", "#3B82F6", "#F59E0B", "#8B5CF6", "#F43F5E", "#10B981", "#06B6D4", "#EC4899"]
TONES = {  # tile background, icon-badge background, accent text
    "mint": ("#E6F7F4", "#CCEFE8", "#0B6F65"), "sky": ("#E8F1FE", "#D0E3FC", "#1D4ED8"),
    "lavender": ("#F1ECFE", "#E0D5FC", "#6D28D9"), "peach": ("#FFF3E2", "#FFE4C2", "#B45309"),
    "rose": ("#FDEDF0", "#FBD5DB", "#BE123C"), "sun": ("#FFF8E1", "#FFE7A3", "#8A5A00"),
}
PILL = {"good": ("#E8F8F0", "#0E8A55"), "watch": ("#FEF3EB", "#C2620A"), "risk": ("#FEECEB", "#D92D20"),
        "info": ("#E8F1FE", "#1D4ED8"), "neutral": ("#EEF2F6", "#3D4946"), "brand": ("#CCEFE8", "#0B6F65"),
        "ai": ("#EDE9FE", "#5B21B6"), "winner": ("#FFC24B", "#14213D"), "white": ("#FFFFFF", "#14213D")}
NAV_ICONS = {"Datasets": "bar_chart", "Prepare": "tune", "Diagnostics": "troubleshoot", "Models": "science",
             "Forecast": "trending_up", "Ask AI": "forum", "History": "history", "Members": "group"}
HEADERS = {  # eyebrow, title, subtitle
    "Datasets": ("Data foundations", "Datasets", "Manage, upload and inspect your business time-series data."),
    "Prepare": ("Data foundations", "Prepare dataset", "Join tables, confirm the columns and fill gaps before forecasting."),
    "Diagnostics": ("Diagnostic engine", "Diagnostics",
                    "Seasonality, stability and data quality, understood before any model runs."),
    "Models": ("Tournament mode", "Model tournament & backtest",
               "Baselines, statistical models and ML compared on the same past windows. No peeking at the future."),
    "Forecast": ("Predictive operations", "Business forecast",
                 "Honest forecasts with uncertainty bands and what-if scenarios."),
    "Ask AI": ("AI copilot", "Ask AI", "Questions about your data and results. Every answer shows the tools it used."),
    "History": ("Audit trail", "History", "Who uploaded, prepared and ran what, and when."),
    "Members": ("Workspace", "Members", "People, roles, invitations and backups."),
}
CONF_TONE = {"High": "good", "Medium": "watch", "Low": "risk"}
TIER_LABEL = {"baseline": "Baseline", "classical": "Classical", "ml": "Machine learning", "deep": "Deep learning"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
@import url('https://fonts.googleapis.com/css2?family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@20..48,300..600,0..1,0');
html, body, .stMarkdown, button, input, textarea, select, label, p {font-family: 'Plus Jakarta Sans', sans-serif;}
.msr {font-family: 'Material Symbols Rounded'; font-weight: normal; font-style: normal; font-size: 20px; line-height: 1;
      display: inline-block; vertical-align: middle; -webkit-font-feature-settings: 'liga'; font-feature-settings: 'liga';}
#MainMenu, footer, .stAppDeployButton, header[data-testid="stHeader"] {display: none !important;}
.stApp {background: #D9F0EC;}
h1, h2, h3, h4 {color: #14213D; letter-spacing: -0.02em;}
p, li {color: #3D4946;}
/* white rounded workbench floating on the mint canvas */
.stMain .block-container {background: #F9FDFC; border-radius: 28px; max-width: 1320px; width: calc(100% - 2.4rem);
        margin: 1rem auto 2rem auto; padding: 1.4rem 2.4rem 3rem 2.4rem;
        box-shadow: 0 12px 36px -6px rgba(14,147,132,.10), 0 4px 16px -2px rgba(20,33,61,.05);}
/* ---------- sidebar — always visible once logged in */
section[data-testid="stSidebar"] {
    background: #0E7A6E;
    width: 268px !important;
    min-width: 268px !important;
    max-width: 268px !important;
    transform: none !important;
}
section[data-testid="stSidebar"][aria-expanded="false"] {
    transform: none !important;
    margin-left: 0 !important;
}
/* hide the collapse arrow inside the sidebar panel */
[data-testid="collapsedControl"] {display: none !important;}
section[data-testid="stSidebar"] * {color: #E4FBF7;}
section[data-testid="stSidebar"] .stButton > button {background: transparent; border: none; justify-content: flex-start;
        padding-left: .4rem; font-weight: 600;}
section[data-testid="stSidebar"] .stButton > button:hover {background: rgba(255,255,255,.10);}
.st-key-nav div[role="radiogroup"] {gap: 4px;}
.st-key-nav div[role="radiogroup"] label > div > div:not([data-testid]) {display: none;}
.st-key-nav div[role="radiogroup"] label {width: 100%; padding: .66rem 1rem; border-radius: 999px; margin: 0;}
.st-key-nav div[role="radiogroup"] label:hover {background: rgba(255,255,255,.10);}
.st-key-nav div[role="radiogroup"] label[data-selected="true"] {background: #FFFFFF; box-shadow: 0 6px 18px rgba(0,0,0,.12);}
.st-key-nav div[role="radiogroup"] label[data-selected="true"] p,
.st-key-nav div[role="radiogroup"] label[data-selected="true"] span {color: #0E7A6E !important; font-weight: 800;}
.st-key-nav p {font-weight: 600; font-size: .97rem;}
.st-key-mode div[role="radiogroup"] {background: rgba(0,0,0,.14); border-radius: 999px; padding: 4px; gap: 0; flex-wrap: nowrap;}
.st-key-mode div[role="radiogroup"] label {flex: 1; justify-content: center; border-radius: 999px; padding: .32rem .4rem; margin: 0;}
.st-key-mode div[role="radiogroup"] label > div > div:not([data-testid]) {display: none;}
.st-key-mode div[role="radiogroup"] label[data-selected="true"] {background: #FFC24B;}
.st-key-mode div[role="radiogroup"] label[data-selected="true"] p {color: #14213D !important; font-weight: 800;}
.st-key-mode label p {font-size: .85rem; font-weight: 600;}
.fs-brand {display: flex; align-items: center; gap: .6rem; margin: .2rem 0 1rem 0;}
.fs-brand .logo {width: 40px; height: 40px; border-radius: 12px; background: #FFC24B; display: grid; place-items: center;}
.fs-brand .logo .msr {color: #14213D !important; font-size: 24px;}
.fs-brand b {display: block; font-size: 1.25rem; font-weight: 800; color: #fff; line-height: 1.1;}
.fs-brand small {font-size: .75rem; opacity: .8;}
.fs-user {display: flex; align-items: center; gap: .7rem; background: rgba(0,0,0,.14); border-radius: 18px; padding: .7rem .8rem;}
.fs-avatar {width: 40px; height: 40px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; flex-shrink: 0;}
.fs-user .name {font-weight: 700; color: #fff; line-height: 1.2;}
.fs-user .ws {font-size: .78rem; opacity: .85;}
.fs-tip {background: #FFE7A3; border-radius: 16px; padding: .75rem .9rem; display: flex; gap: .5rem; align-items: flex-start;}
.fs-tip, .fs-tip * {color: #5E4200 !important; font-size: .8rem; font-weight: 600;}
/* ---------- top bar + page header */
.fs-top {display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.2rem;}
.fs-chip {background: #E6F7F4; border-radius: 999px; padding: .35rem .9rem; font-size: .8rem; font-weight: 600; color: #3D4946;}
.fs-eyebrow {font-size: .74rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; color: #0E9384;}
.fs-eyebrow span {color: #5A6A85; text-transform: none; letter-spacing: 0; font-weight: 600;}
.fs-h1 {font-size: 2.15rem; font-weight: 800; color: #14213D; letter-spacing: -0.03em; margin: .15rem 0 .2rem 0; line-height: 1.15;}
.fs-sub {color: #5A6A85; font-size: .95rem; margin-bottom: 1.2rem;}
/* ---------- stat tiles */
.fs-kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 16px; margin: .2rem 0 1.4rem 0;}
.fs-kpi {border-radius: 22px; padding: 1.1rem 1.15rem; transition: transform .15s ease;}
.fs-kpi:hover {transform: translateY(-2px);}
.fs-kpi .top {display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: .8rem;}
.fs-kpi .ic {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;}
.fs-kpi .tag {background: rgba(255,255,255,.85); border-radius: 999px; padding: .2rem .6rem; font-size: .72rem; font-weight: 700; color: #14213D;}
.fs-kpi .lb {font-size: .72rem; font-weight: 700; color: #5A6A85; text-transform: uppercase; letter-spacing: .05em;}
.fs-kpi .vl {font-size: 1.75rem; font-weight: 800; color: #14213D; letter-spacing: -0.02em; line-height: 1.25;
        font-variant-numeric: tabular-nums; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.fs-kpi .vl small {font-size: .85rem; font-weight: 600; color: #5A6A85; margin-left: .25rem;}
.fs-kpi .ft {font-size: .78rem; font-weight: 600; margin-top: .3rem; display: flex; gap: .3rem; align-items: center;}
.fs-kpi .ft .msr {font-size: 16px;}
/* ---------- pills, cards, rows */
.fs-pill {display: inline-flex; align-items: center; gap: .2rem; padding: .22rem .7rem; border-radius: 999px; font-size: .73rem;
        font-weight: 700; white-space: nowrap; vertical-align: middle;}
.fs-pill .msr {font-size: 14px;}
.fs-card {background: #fff; border: 1px solid #EBF2F0; border-radius: 28px; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;
        box-shadow: 0 12px 36px -6px rgba(14,147,132,.08), 0 4px 16px -2px rgba(20,33,61,.04);}
.fs-card-h {display: flex; justify-content: space-between; align-items: flex-start; gap: 1rem; margin-bottom: .8rem;}
.fs-card-h h4 {margin: 0; font-size: 1.2rem; font-weight: 800;}
.fs-card-h p {margin: .15rem 0 0 0; font-size: .85rem; color: #5A6A85;}
.fs-row {display: flex; align-items: center; gap: .9rem; padding: .75rem .6rem; border-radius: 16px;}
.fs-row + .fs-row {border-top: 1px solid #F0F6F5;}
.fs-row:hover {background: #F4FAF9;}
.fs-row .ico {width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center; flex-shrink: 0;}
.fs-row .main {flex: 1; min-width: 0;}
.fs-row .t {font-weight: 700; color: #14213D; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.fs-row .s {font-size: .8rem; color: #5A6A85;}
.fs-row .r {font-size: .8rem; color: #5A6A85; text-align: right; white-space: nowrap;}
.fs-insight {border-radius: 18px; padding: .9rem 1rem; margin-bottom: .7rem; display: flex; gap: .8rem;}
.fs-insight .msr {font-size: 22px;}
.fs-insight b {color: #14213D;} .fs-insight p {margin: .2rem 0 0 0; font-size: .87rem; color: #3D4946;}
/* leaderboard */
.fs-lb {width: 100%;}
.fs-lb .hd, .fs-lb .ln {display: grid; grid-template-columns: 46px 1.6fr 1.4fr 1.5fr .8fr .9fr; gap: .6rem; align-items: center;}
.fs-lb .hd {font-size: .7rem; font-weight: 700; color: #5A6A85; text-transform: uppercase; letter-spacing: .05em;
        padding: 0 .4rem .5rem .4rem; border-bottom: 1px solid #EBF2F0;}
.fs-lb .ln {padding: .75rem .4rem; border-bottom: 1px solid #F0F6F5; border-radius: 12px;}
.fs-lb .ln:hover {background: #F4FAF9;}
.fs-lb .rank {width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; font-size: .85rem;}
.fs-lb .nm b {color: #14213D; display: block;} .fs-lb .nm span {font-size: .78rem; color: #5A6A85;}
.fs-lb .bar {background: #EEF2F6; border-radius: 6px; height: 6px; margin-top: 5px;}
.fs-lb .bar div {height: 6px; border-radius: 6px;}
.fs-lb .num {font-weight: 700; color: #14213D; font-variant-numeric: tabular-nums;}
.fs-up {color: #12B76A; font-weight: 800;} .fs-down {color: #F04438; font-weight: 800;}
/* hero */
.fs-hero {display: flex; align-items: center; justify-content: space-between; gap: 1rem; border-radius: 28px; padding: 1.6rem 2rem;
        background: linear-gradient(110deg, #E6F7F4 0%, #E8F1FE 60%, #E6F7F4 100%); margin-bottom: 1.4rem; overflow: hidden;}
.fs-hero h2 {font-size: 1.7rem; font-weight: 800; margin: 0 0 .4rem 0; line-height: 1.2;}
.fs-hero p {color: #3D4946; margin: 0; max-width: 600px;}
/* banners */
.fs-banner {display: flex; gap: .8rem; align-items: center; border-radius: 18px; padding: .85rem 1.1rem; margin-bottom: 1rem;}
.fs-banner .msr {font-size: 22px;} .fs-banner b {color: #14213D;} .fs-banner span {font-size: .85rem;}
/* step header */
.fs-step {display: flex; gap: .9rem; align-items: flex-start; margin-bottom: .6rem;}
.fs-step .n {width: 36px; height: 36px; border-radius: 50%; background: #FFE7A3; color: #14213D; font-weight: 800; display: grid;
        place-items: center; flex-shrink: 0;}
.fs-step .tx {flex: 1;} .fs-step h3 {margin: 0; font-size: 1.2rem; font-weight: 800;} .fs-step p {margin: .1rem 0 0 0; font-size: .85rem; color: #5A6A85;}
.fs-mini {font-size: .72rem; font-weight: 700; color: #5A6A85; text-transform: uppercase; letter-spacing: .05em;}
.fs-big {font-size: 1.5rem; font-weight: 800; color: #14213D; font-variant-numeric: tabular-nums;}
.fs-muted {color: #5A6A85; font-size: .88rem;}
[data-testid="stHeaderActionElements"], .fs-step h3 a, .fs-card h4 a {display: none !important;}
/* ---------- keyed Streamlit containers become cards: key="card_x", "mint_x", "sky_x", ... */
[class*="st-key-card_"] {background: #fff; border: 1px solid #EBF2F0; border-radius: 28px; padding: 1.4rem 1.6rem;
        box-shadow: 0 12px 36px -6px rgba(14,147,132,.08), 0 4px 16px -2px rgba(20,33,61,.04);}
[class*="st-key-mint_"] {background: #E6F7F4; border-radius: 22px; padding: 1rem 1.1rem;}
[class*="st-key-sky_"] {background: #E8F1FE; border-radius: 22px; padding: 1rem 1.1rem;}
[class*="st-key-lav_"] {background: #F1ECFE; border-radius: 22px; padding: 1rem 1.1rem;}
[class*="st-key-peach_"] {background: #FFF3E2; border-radius: 22px; padding: 1rem 1.1rem;}
[class*="st-key-rose_"] {background: #FDEDF0; border: 1px solid #FBD5DB; border-radius: 22px; padding: 1.2rem 1.4rem;}
[class*="st-key-gray_"] {background: #F4F7F6; border-radius: 22px; padding: 1rem 1.1rem;}
[class*="st-key-white_"] {background: #fff; border-radius: 18px; padding: .9rem 1rem; box-shadow: 0 2px 8px rgba(20,33,61,.05);}
/* ---------- Streamlit widgets */
.stButton > button, .stDownloadButton > button, .stLinkButton > a, .stFormSubmitButton > button {border-radius: 12px; font-weight: 700;
        min-height: 44px;}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stLinkButton > a[kind="primary"],
.stDownloadButton > button[kind="primary"] {background: #0E9384; border-color: #0E9384; color: #fff;
        box-shadow: 0 4px 12px rgba(14,147,132,.24);}
.stButton > button[kind="primary"]:hover {background: #0B7C6F; border-color: #0B7C6F;}
.stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {background: #fff; border: 1.5px solid #0E9384; color: #0E9384;}
div[data-baseweb="select"] > div, .stTextInput input, .stNumberInput input, .stDateInput input {border-radius: 12px !important;}
div[data-testid="stForm"] {border-radius: 22px; border: 1px solid #EBF2F0; background: #fff;}
div[data-testid="stExpander"] details {border-radius: 18px; border: 1px solid #EBF2F0; background: #fff;}
div[data-testid="stDataFrame"] {border-radius: 16px; overflow: hidden; border: 1px solid #EBF2F0;}
div[data-testid="stPlotlyChart"] {border-radius: 18px;}
[data-testid="stFileUploaderDropzone"] {background: #E6F7F4; border: 2px dashed #9FD9CF; border-radius: 22px; padding: 2.2rem 2rem;}
[data-testid="stFileUploaderDropzoneInstructions"] span {color: #14213D; font-weight: 600;}
.stButton button p, .stDownloadButton button p, .stLinkButton a p, .stFormSubmitButton button p {color: inherit !important;}
.st-key-mode div[role="radiogroup"] {width: 100%;}
div[data-testid="stAlert"] {border-radius: 16px;}
.st-key-card_invite code {font-size: 1.7rem !important; font-weight: 800; letter-spacing: .18em; color: #0E7A6E !important;}
.st-key-card_invite pre {background: #E6F7F4 !important; border-radius: 16px; padding: 1rem 1.2rem !important;}
[data-testid="stBottom"] > div, [data-testid="stBottomBlockContainer"] {background: transparent !important;}
[data-testid="stChatInput"] {border-radius: 18px; border: 1.5px solid #D2E2DF; box-shadow: 0 12px 36px -6px rgba(14,147,132,.15);}
.stProgress > div > div > div > div {background: #0E9384;}
</style>
"""

ILLUSTRATION = """<svg width="250" height="150" viewBox="0 0 250 150" xmlns="http://www.w3.org/2000/svg">
<rect x="20" y="92" width="24" height="46" rx="8" fill="#BFE3DC"/><rect x="56" y="70" width="24" height="68" rx="8" fill="#56637F"/>
<rect x="92" y="46" width="24" height="92" rx="8" fill="#0E9384"/><rect x="128" y="60" width="24" height="78" rx="8" fill="#7EE8D6"/>
<rect x="164" y="26" width="24" height="112" rx="8" fill="#8A5A00"/>
<path d="M14 118 C 60 108, 80 84, 104 76 S 160 48, 214 40" stroke="#0E9384" stroke-width="3" fill="none" stroke-dasharray="7 6" stroke-linecap="round"/>
<circle cx="104" cy="76" r="5" fill="#14213D"/><circle cx="160" cy="54" r="5" fill="#14213D"/><circle cx="218" cy="40" r="7" fill="#FFC24B"/>
<rect x="96" y="52" width="16" height="12" rx="3" fill="#FFC24B" opacity=".9"/></svg>"""


def esc(value) -> str:
    """Anything typed by a user (dataset, workspace, people names) is escaped before it goes into HTML."""
    return html.escape(str(value))


def mi(name: str, color: str = "", size: int = 20) -> str:
    """A Material Symbols icon (the icon set used in the Stitch design)."""
    style = f"font-size:{size}px;" + (f"color:{color};" if color else "")
    return f'<span class="msr" style="{style}">{name}</span>'


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def topbar(ctx):
    st.markdown(f'<div class="fs-top"><span class="fs-chip">Workspace: {esc(ctx.ws.name)}</span>'
                f'{avatar(ctx.user.name or ctx.user.email or "You", 0)}</div>', unsafe_allow_html=True)


def page_header(page: str, crumb: str = "", where=None):
    eyebrow, title, sub = HEADERS[page]
    crumb_html = f' <span>/ {esc(crumb)}</span>' if crumb else ""
    (where or st).markdown(f'<div class="fs-eyebrow">{esc(eyebrow)}{crumb_html}</div><div class="fs-h1">{esc(title)}</div>'
                           f'<div class="fs-sub">{esc(sub)}</div>', unsafe_allow_html=True)


def hero(title: str, text: str, tag_html: str = ""):
    st.markdown(f'<div class="fs-hero"><div><h2>{esc(title)} {tag_html}</h2><p>{esc(text)}</p></div>{ILLUSTRATION}</div>',
                unsafe_allow_html=True)


def pill(text, tone: str = "neutral", icon: str = "") -> str:
    bg, fg = PILL.get(tone, PILL["neutral"])
    return f'<span class="fs-pill" style="background:{bg};color:{fg}">{mi(icon, fg, 14) if icon else ""}{esc(text)}</span>'


def kpis(items: list):
    """Pastel stat tiles. Each item: icon (Material name), label, value, tone, and optionally unit, tag (corner pill),
    foot (small line under the value), foot_tone ('up' green / 'down' red / default accent), foot_icon."""
    cells = []
    for it in items:
        bg, badge, accent = TONES[it.get("tone", "mint")]
        tag = f'<span class="tag">{esc(it["tag"])}</span>' if it.get("tag") else ""
        unit = f'<small>{esc(it["unit"])}</small>' if it.get("unit") else ""
        foot = ""
        if it.get("foot"):
            colour = {"up": "#12B76A", "down": "#F04438"}.get(it.get("foot_tone"), accent)
            foot = f'<div class="ft" style="color:{colour}">{mi(it.get("foot_icon", "info"), colour, 16)}{esc(it["foot"])}</div>'
        cells.append(f'<div class="fs-kpi" style="background:{bg}"><div class="top"><div class="ic" style="background:{badge}">'
                     f'{mi(it["icon"], accent, 22)}</div>{tag}</div><div class="lb">{esc(it["label"])}</div>'
                     f'<div class="vl" title="{esc(it["value"])}">{esc(it["value"])}{unit}</div>{foot}</div>')
    st.markdown(f'<div class="fs-kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


def row(icon: str, tone: str, title, sub="", right_html: str = "") -> str:
    """One list line: tinted icon, title + subtitle, right-hand pills/text. Title and subtitle are escaped here."""
    _, badge, accent = TONES[tone]
    return (f'<div class="fs-row"><div class="ico" style="background:{badge}">{mi(icon, accent, 22)}</div><div class="main">'
            f'<div class="t">{esc(title)}</div><div class="s">{esc(sub)}</div></div>{right_html}</div>')


def card_head(title: str, sub: str = "", right_html: str = "") -> str:
    sub_html = f"<p>{esc(sub)}</p>" if sub else ""
    return f'<div class="fs-card-h"><div><h4>{esc(title)}</h4>{sub_html}</div><div>{right_html}</div></div>'


def card(title: str, body_html: str, sub: str = "", right_html: str = ""):
    st.markdown(f'<div class="fs-card">{card_head(title, sub, right_html)}{body_html}</div>', unsafe_allow_html=True)


def banner(icon: str, tone: str, title: str, text: str = ""):
    bg, fg = {"watch": ("#FFF3E2", "#B45309"), "risk": ("#FEECEB", "#D92D20"), "info": ("#E8F1FE", "#1D4ED8"),
              "good": ("#E8F8F0", "#0E8A55"), "ai": ("#F1ECFE", "#6D28D9")}[tone]
    st.markdown(f'<div class="fs-banner" style="background:{bg}">{mi(icon, fg, 22)}<div><b>{esc(title)}</b><br>'
                f'<span style="color:{fg}">{esc(text)}</span></div></div>', unsafe_allow_html=True)


def avatar(name: str, i: int = 0) -> str:
    tone = list(TONES.values())[i % len(TONES)]
    initials = "".join(p[0] for p in str(name).split()[:2]).upper() or "?"
    return f'<div class="fs-avatar" style="background:{tone[1]};color:{tone[2]}">{esc(initials)}</div>'


def step(n: int, title: str, sub: str = "", status_html: str = ""):
    st.markdown(f'<div class="fs-step"><div class="n">{n}</div><div class="tx"><h3>{esc(title)}</h3>'
                f'<p>{esc(sub)}</p></div>{status_html}</div>', unsafe_allow_html=True)


def styled(fig: go.Figure, height: int = 380, title: str = "") -> go.Figure:
    """One chart style: white, soft grid, design colours, rounded bars, legend on top."""
    fig.update_layout(template="plotly_white", colorway=PALETTE, height=height,
                      title={"text": f"<b>{title}</b>" if title else "", "x": 0.01, "y": 0.97,
                             "font": {"size": 16, "color": NAVY}},
                      margin={"l": 10, "r": 10, "t": 75 if title else 35, "b": 10},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
                      font={"family": "Plus Jakarta Sans, sans-serif", "color": SLATE, "size": 12},
                      hovermode="x unified", plot_bgcolor="#fff", paper_bgcolor="rgba(0,0,0,0)", bargap=0.35,
                      hoverlabel={"bgcolor": "#fff", "bordercolor": "#E2EEEB", "font": {"color": NAVY}})
    fig.update_traces(selector={"type": "bar"}, marker_cornerradius=6)
    fig.update_xaxes(showgrid=False, linecolor="#E2EEEB")
    fig.update_yaxes(gridcolor="#EEF5F3", zeroline=False)
    return fig


def is_caution(reason: str) -> bool:
    """Confidence reasons that lower the score (forecast.confidence_label wording) get a warning icon, not a tick."""
    text = reason.lower()
    return any(w in text for w in ("not beat", "no better", "high (", "short", "outlier", "zeros"))


def reason_html(reason: str) -> str:
    warn = is_caution(reason)
    return (f'<div class="fs-insight" style="background:{"#FFF3E2" if warn else "#F4FAF9"}">'
            f'{mi("error" if warn else "check_circle", "#C2620A" if warn else TEAL)}<div><p style="margin:0">{esc(reason)}</p>'
            f'</div></div>')


def go_to(page: str):
    """Button callback: switch the sidebar page (runs before the rerun, so it may change the nav widget)."""
    S["nav"] = page


@dataclass
class Ctx:
    """Who is looking at which workspace, with what role."""
    user: auth.AuthUser
    ws: store.Workspace
    role: str
    mode: str                      # "Business" or "Technical"

    def can(self, minimum: str) -> bool:
        return workspace.ROLES[self.role] >= workspace.ROLES[minimum]

    @property
    def technical(self) -> bool:
        return self.mode == "Technical"


# ======================================================================================= cached helpers
@st.cache_resource
def startup() -> None:
    """Once per server start: make sure the private Storage bucket exists. A failure is only logged: the bucket
    may already exist, and real storage problems show up as clear errors on upload."""
    try:
        storage.ensure_bucket()
    except Exception as exc:                                       # noqa: BLE001
        logging.warning("Could not check the Storage bucket: %s", exc)


@st.cache_data(show_spinner=False, max_entries=8)
def load_df(path: str) -> pd.DataFrame:
    """A stored dataset. The path contains the content hash, so a cached copy can never be stale."""
    return storage.read(path)


@st.cache_data(show_spinner="Analysing the data...", max_entries=8)
def diagnose(path: str, season_length: int) -> dict:
    return diagnostics.run(load_df(path), season_length)


@st.cache_resource
def get_llm():
    """One AI client for all sessions; None when no API key is configured."""
    try:
        return llm.LLMClient()
    except llm.LLMError:
        return None


@st.cache_data(show_spinner=False, max_entries=16)
def table_info(paths: tuple, names: tuple) -> dict:
    """Load the chosen files into DuckDB: table names, columns, and suggested join keys (for the dropdowns)."""
    con, tables = ingest.load_files(dict(zip(names, paths)))
    cols = {t: [r[0] for r in con.execute(f'DESCRIBE "{t}"').fetchall()] for t in tables}
    sugg = [(s.spec.left_table, s.spec.left_col, s.spec.right_table, s.spec.right_col, s.spec.how)
            for s in ingest.suggest_join_keys(con, tables)]
    return {"tables": tables, "columns": cols, "suggestions": sugg}


@st.cache_data(show_spinner="Joining tables...", max_entries=8)
def run_join(paths: tuple, names: tuple, joins: tuple) -> tuple:
    """User's join choices win; with none, the app decides; if it cannot, NeedsUserInput is raised."""
    con, _ = ingest.load_files(dict(zip(names, paths)))
    r = ingest.join_tables(con, joins=[ingest.JoinSpec(*j) for j in joins] or None)
    return r.df, r.sql, r.source, [dataclasses.asdict(j) for j in r.joins]


# ======================================================================================= small UI helpers
def fmt_bytes(n: float) -> str:
    return f"{n / 2**20:.1f} MB" if n >= 2**20 else f"{n / 1024:.0f} KB"


def people(ctx: Ctx) -> dict:
    return {str(m["user_id"]): m["display_name"] for m in workspace.members(ctx.ws.id, ctx.user.user_id)}


def ai_client_or_notice():
    client = get_llm()
    if client is None:
        st.info("The AI helper is not configured (no GROQ_API_KEY / GEMINI_API_KEY). Everything else still works.")
    return client


def show_disclaimer():
    st.caption("ℹ️ " + llm.DISCLAIMER)


def pick_dataset(ctx: Ctx, kind: str = "prepared", key: str = "ds"):
    """Dropdown of datasets of one kind; returns the chosen Dataset or None (with a hint)."""
    items = [d for d in store.list_datasets(ctx.ws.id) if d.kind == kind]
    if not items:
        st.info("No prepared datasets yet. Upload a file in **Datasets**, then use **Prepare**."
                if kind == "prepared" else "No uploaded files yet. Use **Datasets** to upload.")
        return None
    label = {d.id: f"{d.name} (v{d.version}, {d.n_rows:,} rows)" if kind == "prepared" else f"{d.name} ({d.n_rows:,} rows)"
             for d in items}
    return st.selectbox("Dataset", items, format_func=lambda d: label[d.id], key=key)


def line_chart(history: pd.DataFrame, uids: list, title: str = "") -> go.Figure:
    fig = go.Figure()
    for uid in uids:
        h = history[history["unique_id"] == uid]
        fig.add_scatter(x=h["ds"], y=h["y"], mode="lines", name=str(uid))
    return styled(fig, 380, title)


# ======================================================================================= login
def login_gate() -> auth.AuthUser:
    """Finish a login if the browser just came back from Google / the email link; otherwise show the login page."""
    qp = st.query_params
    if any(k in qp for k in ("code", "error", "error_description")):
        try:
            user = auth.complete_login(qp)
            S[auth.STATE_KEY] = user
            workspace.ensure_profile(user.user_id, user.email, user.name)
        except auth.AuthError as exc:
            S["login_error"] = str(exc)
        st.query_params.clear()
        st.rerun()
    try:
        return auth.current_user(S)
    except auth.AuthError:
        pass

    st.write("")
    left, right = st.columns([1.3, 1], gap="large", vertical_alignment="center")
    with left:
        st.markdown(f'<div class="fs-brand"><div class="logo">{mi("insights")}</div><div><b style="color:{NAVY}">'
                    f'ForeSightTS</b></div>{pill("Decision workbench", "brand")}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="fs-h1" style="font-size:2.3rem;margin-top:.6rem">Forecast your business time series, '
                    f'compare models honestly, and decide with your team.</div><p class="fs-sub" style="font-size:1rem">'
                    f'Upload sales or demand data, let the app clean it, see how every model would have done on your '
                    f'own history, and share the results with your team.</p>', unsafe_allow_html=True)
        features = [("science", "mint", "Fair model race", "No leakage",
                     "Baselines, statistical models and ML scored on the same past windows."),
                    ("stacked_line_chart", "peach", "Honest forecasts", "80/95% bands",
                     "Uncertainty bands, a confidence label and what-if scenarios."),
                    ("group", "lavender", "Built for teams", "Multi-player",
                     "Shared workspaces, roles, edit locks and saved AI chats.")]
        st.markdown("".join(f'<div class="fs-insight" style="background:{TONES[t][0]};align-items:center">'
                            f'<div class="fs-kpi" style="padding:0"><div class="ic" style="background:{TONES[t][1]}">'
                            f'{mi(i, TONES[t][2], 22)}</div></div><div><b>{title}</b> {pill(tag, "white")}'
                            f'<p>{text}</p></div></div>' for i, t, title, tag, text in features), unsafe_allow_html=True)
    with right, st.container(key="card_login"):
        st.markdown(f'{pill("Google & email link sign-in", "brand", "verified_user")}'
                    f'<div class="fs-h1" style="font-size:1.6rem;margin-top:.8rem">Welcome to ForeSightTS</div>'
                    f'<p class="fs-muted">Sign in to open your team\'s workspaces and forecasts.</p>', unsafe_allow_html=True)
        if S.get("login_error"):
            st.error(S.pop("login_error"))
        try:
            if "google_url" not in S:
                S["google_url"] = auth.google_login_url()
            st.link_button("Continue with Google", S["google_url"], icon=":material/login:", width="stretch")
            st.markdown('<p class="fs-muted" style="text-align:center;margin:.7rem 0">or sign in via email</p>',
                        unsafe_allow_html=True)
            with st.form("magic", border=False):
                email = st.text_input("Work email address", placeholder="you@company.com")
                if st.form_submit_button("Email me a sign-in link", type="primary", icon=":material/mail:",
                                         width="stretch"):
                    auth.send_magic_link(email)
                    st.success("Check your inbox and open the link in this browser.")
        except auth.AuthError as exc:
            st.error(str(exc))
        st.markdown(f'<div class="fs-insight" style="background:#F4FAF9;margin-top:.8rem">{mi("key_off", TEAL)}<div>'
                    f'<p style="margin:0">No password needed. We keep only your name and email, so teammates can see '
                    f'who changed what.</p></div></div>', unsafe_allow_html=True)
    st.stop()


# ======================================================================================= workspace picker
def workspace_gate(user: auth.AuthUser) -> tuple:
    """Returns (workspace, role) of the selected workspace, or shows the picker."""
    mine = workspace.list_for_user(user.user_id)
    chosen = next(((w, r) for w, r in mine if str(w.id) == S.get("ws_id")), None)
    if chosen:
        return chosen
    st.title("Your workspaces")
    st.markdown('<p class="fs-muted">A workspace is a shared space for datasets, models and chats. '
                'Invite teammates with its code.</p>', unsafe_allow_html=True)
    if mine:
        grid = st.columns(3)
        for i, (w, role) in enumerate(mine):
            with grid[i % 3].container(border=True):
                st.markdown(f"#### 📁 {w.name}")
                st.markdown(pill(role, "brand"), unsafe_allow_html=True)
                st.write("")
                if st.button("Open", key=f"open_{w.id}", width="stretch"):
                    S["ws_id"] = str(w.id)
                    st.rerun()
    else:
        st.info("You are not in any workspace yet. Create one, or join with a code from a teammate.")
    st.write("")
    new, join = st.columns(2)
    with new.form("create"):
        st.markdown("#### ➕ New workspace")
        name = st.text_input("Create a workspace", placeholder="e.g. Retail demand 2026")
        if st.form_submit_button("Create"):
            S["ws_id"] = str(workspace.create(user.user_id, name).id)
            st.rerun()
    with join.form("join"):
        st.markdown("#### 🔑 Join a team")
        code = st.text_input("Join with a code", placeholder="8-character code")
        if st.form_submit_button("Join"):
            S["ws_id"] = str(workspace.join(user.user_id, code).id)
            st.rerun()
    st.stop()


# ======================================================================================= Datasets
def page_datasets(ctx: Ctx):
    items = store.list_datasets(ctx.ws.id)
    runs = store.list_runs(ctx.ws.id)
    used = store.workspace_usage_bytes(ctx.ws.id)
    now = pd.Timestamp.now(tz="UTC")
    week_ago, today = now - pd.Timedelta(days=7), now.normalize()

    left, right = st.columns([2.2, 1], vertical_alignment="center")
    page_header("Datasets", "Time-series pipeline", where=left)
    right.markdown(f'<div class="fs-row" style="background:#E6F7F4;border-radius:999px">'
                   f'<div class="ico" style="background:#0E9384;width:38px;height:38px;border-radius:50%">{mi("folder_open", "#fff")}</div>'
                   f'<div class="main"><div class="t">{esc(ctx.ws.name)}</div><div class="s">Your role: {esc(ctx.role)}</div></div>'
                   f'{pill("Active", "white")}</div>', unsafe_allow_html=True)

    first = (ctx.user.name or ctx.user.email or "there").split()[0].split("@")[0]
    new_week = [d for d in items if pd.Timestamp(d.created_at) >= week_ago]
    hero(f"Welcome back, {first} 👋",
         "Upload a sales or demand file, prepare it once, and every teammate can run models and forecasts on it."
         if not items else f"Your team added {len(new_week)} file(s) this week and has run {len(runs)} model "
                           f"tournament(s) in this workspace. Pick up where you left off.",
         pill(f"{len(runs)} run{'s' if len(runs) != 1 else ''}", "winner") if runs else "")

    raw = [d for d in items if d.kind == "raw"]
    prepared = [d for d in items if d.kind == "prepared"]
    kpis([{"icon": "folder", "label": "Uploaded files", "value": len(raw), "tone": "mint",
           "tag": f"+{sum(d.kind == 'raw' for d in new_week)} this week"},
          {"icon": "tune", "label": "Prepared versions", "value": len(prepared), "tone": "sky",
           "tag": f"{len({d.parent_id for d in prepared})} source(s)"},
          {"icon": "science", "label": "Model runs", "value": len(runs), "tone": "mint",
           "tag": f"+{sum(pd.Timestamp(r.created_at) >= today for r in runs)} today"},
          {"icon": "database", "label": "Storage used", "value": fmt_bytes(used), "tone": "peach",
           "unit": f"/ {fmt_bytes(storage.MAX_WORKSPACE_BYTES)}",
           "tag": f"{used / storage.MAX_WORKSPACE_BYTES:.0%} used"}])

    if ctx.can("editor"):
        files = st.file_uploader("Drop your sales or demand files here (CSV, TSV or Parquet; dates, gaps and "
                                 "frequency are detected automatically)", type=["csv", "tsv", "txt", "parquet"],
                                 accept_multiple_files=True, key=f"upl_{S.get('upl_n', 0)}")
        if files and st.button("Upload", type="primary", icon=":material/cloud_upload:"):
            for f in files:
                tmp = Path(tempfile.mkdtemp())
                try:
                    src = tmp / f.name
                    src.write_bytes(f.getbuffer())
                    sf = storage.upload_file(src, ctx.ws.id, store.workspace_usage_bytes(ctx.ws.id))
                    _, created = store.save_dataset(ctx.ws.id, src.stem, "raw", sf.content_hash, sf.path,
                                                    sf.size_bytes, sf.n_rows, ctx.user.user_id)
                    st.success(f"{f.name}: " + ("uploaded." if created else "this exact file is already in the workspace."))
                except EXPECTED_ERRORS as exc:
                    st.error(f"{f.name}: {exc}")
                finally:
                    shutil.rmtree(tmp, ignore_errors=True)
            S["upl_n"] = S.get("upl_n", 0) + 1
    else:
        banner("visibility", "info", "View only", "You can view and preview datasets. Uploading needs the editor role.")

    if not items:
        st.info("Nothing here yet.")
        return
    st.write("")
    who = people(ctx)
    files_col, preview_col = st.columns([1, 1.25], gap="large")
    with files_col:
        kind = st.segmented_control("Show", ["All", "Prepared", "Raw files"], default="All", key="ds_filter",
                                    label_visibility="collapsed") or "All"
        shown = [d for d in reversed(items)
                 if kind == "All" or (kind == "Prepared") == (d.kind == "prepared")]
        lines = []
        for d in shown:
            lease = store.get_lease(d.id) if d.kind == "raw" else None
            status = (pill(f"being edited by {lease['name']}", "watch", "edit") if lease else
                      pill(f"Prepared v{d.version}", "good") if d.kind == "prepared" else pill("Raw file", "info"))
            lines.append(row("auto_awesome" if d.kind == "prepared" else "description",
                             "mint" if d.kind == "prepared" else "sky", d.name,
                             f"{d.n_rows:,} rows · {fmt_bytes(d.size_bytes)} · by {who.get(str(d.created_by), '?')}",
                             f'<div class="r">{status}<br>{d.created_at:%d %b, %H:%M}</div>'))
        card("Your files", "".join(lines) or '<p class="fs-muted">No files of this kind.</p>',
             right_html=pill(len(shown), "neutral"))

    with preview_col, st.container(key="card_preview"):
        chosen = st.selectbox("Preview / delete", items, format_func=lambda d: f"{d.name} ({d.kind})", key="ds_pick")
        df = load_df(chosen.storage_path)
        meta = f"{df.shape[1]} columns"
        if chosen.schema_json:
            meta += f" · frequency {chosen.schema_json.get('freq', '?')} · target {chosen.schema_json.get('target_col', '?')}"
        st.markdown(card_head(chosen.name, meta, pill(f"Prepared v{chosen.version}" if chosen.kind == "prepared"
                                                      else "Raw file", "good" if chosen.kind == "prepared" else "info")),
                    unsafe_allow_html=True)
        st.dataframe(df.head(20), hide_index=True, height=260)
        nulls = int(df.isna().sum().sum())
        series = df["unique_id"].nunique() if "unique_id" in df.columns else None
        with st.container(key="mint_ready"):
            c = st.columns(3)
            c[0].markdown(f'<div class="fs-mini">Missing values</div><div class="fs-big" style="color:'
                          f'{"#0E8A55" if not nulls else "#C2620A"}">{nulls:,}</div>', unsafe_allow_html=True)
            c[1].markdown(f'<div class="fs-mini">Rows</div><div class="fs-big">{len(df):,}</div>', unsafe_allow_html=True)
            c[2].markdown(f'<div class="fs-mini">{"Series" if series is not None else "Forecast-ready"}</div>'
                          f'<div class="fs-big" style="color:#0E9384">{series if series is not None else "Prepare first"}</div>',
                          unsafe_allow_html=True)
        if ctx.can("editor"):
            c = st.columns(2)
            c[0].button("Prepare a new version", icon=":material/tune:", on_click=go_to, args=("Prepare",),
                        type="primary", width="stretch")
            if chosen.kind == "prepared":
                c[1].button("Inspect diagnostics", icon=":material/troubleshoot:", on_click=go_to,
                            args=("Diagnostics",), width="stretch")
            if st.checkbox("I understand that deleting removes everything built from this file", key="del_ok") and \
                    st.button(f"Delete '{chosen.name}'", icon=":material/delete:"):
                storage.delete(store.delete_dataset(ctx.ws.id, chosen.id))
                st.rerun()


# ======================================================================================= Prepare
def page_prepare(ctx: Ctx):
    if not ctx.can("editor"):
        page_header("Prepare", "Draft")
        st.info("Preparing data needs the editor role.")
        return
    raws = [d for d in store.list_datasets(ctx.ws.id) if d.kind == "raw"]
    if not raws:
        page_header("Prepare", "Draft")
        st.info("Upload a file first (Datasets page).")
        return
    head, pick = st.columns([1.6, 1], vertical_alignment="bottom")
    chosen = pick.multiselect("Files to use (the first one is the main table)", raws, default=raws[:1],
                              format_func=lambda d: d.name, key="prep_files")
    primary = chosen[0] if chosen else None
    versions = [d for d in store.list_datasets(ctx.ws.id) if d.kind == "prepared" and primary and d.parent_id == primary.id]
    page_header("Prepare", f"next version v{len(versions) + 1}" if primary else "Draft", where=head)
    if not chosen:
        return

    # --- edit lease: one editor at a time per dataset
    if S.get("lease_ds") and S["lease_ds"] != str(primary.id):
        store.release_lease(S["lease_ds"], ctx.user.user_id)
        S.pop("lease_ds")
    lease = store.get_lease(primary.id)
    if lease and str(lease["user_id"]) == str(ctx.user.user_id):
        store.refresh_lease(primary.id, ctx.user.user_id)
    elif lease:
        st.warning(f"{lease['name']} is editing '{primary.name}' until {lease['expires_at']:%H:%M}. "
                   "You can still read it in Datasets; try again when they finish.", icon=":material/lock:")
        return
    else:
        with st.container(key="card_lease"):
            st.markdown(card_head("Reserve this file to edit it",
                                  "One person edits a file at a time, so nobody overwrites anyone. You keep it for "
                                  "15 minutes of activity; others can still read it.", pill("Not reserved", "neutral")),
                        unsafe_allow_html=True)
            if st.button("Start editing", type="primary", icon=":material/edit:"):
                if store.acquire_lease(primary.id, ctx.user.user_id):
                    S["lease_ds"] = str(primary.id)
                    st.rerun()
                st.warning("Someone just started editing this file. Try again soon.")
        return
    S["lease_ds"] = str(primary.id)
    banner("edit_note", "good", f"You are editing '{primary.name}'",
           f"Reserved for you; teammates see it as being edited. Saving creates version v{len(versions) + 1}.")

    paths = tuple(str(storage.fetch(d.storage_path)) for d in chosen)
    names = tuple(d.name for d in chosen)

    # --- 1. join
    with st.container(key="card_step1"):
        info = table_info(paths, names)
        tables = info["tables"]
        status = pill("Single table", "neutral") if len(tables) == 1 else pill("Configured", "good", "check_circle")
        step(1, "Join tables (optional)", "Combine transactions with store details, promotions or holidays.", status)
        joins = []
        if len(tables) > 1:
            if info["suggestions"]:
                g = info["suggestions"][0]
                st.markdown(pill(f"Auto-detected match: {g[0]}.{g[1]} = {g[2]}.{g[3]}", "watch", "lightbulb"),
                            unsafe_allow_html=True)
            for i in range(len(tables) - 1):
                guess = info["suggestions"][i] if i < len(info["suggestions"]) else None
                with st.container(key=f"mint_join{i}"):
                    c = st.columns([2, 2, 1.4, 2, 2])
                    lt = c[0].selectbox("Left table", ["—"] + tables, key=f"lt{i}",
                                        index=tables.index(guess[0]) + 1 if guess else 0)
                    if lt == "—":
                        continue
                    lc = c[1].selectbox("Column", info["columns"][lt], key=f"lc{i}_{lt}",
                                        index=info["columns"][lt].index(guess[1]) if guess and guess[0] == lt else 0)
                    how = c[2].selectbox("Type", ["left", "inner", "full"], key=f"how{i}")
                    rt = c[3].selectbox("Right table", tables, key=f"rt{i}", index=tables.index(guess[2]) if guess else 0)
                    rc = c[4].selectbox("Column ", info["columns"][rt], key=f"rc{i}_{rt}",
                                        index=info["columns"][rt].index(guess[3]) if guess and guess[2] == rt else 0)
                    joins.append((lt, lc, rt, rc, how))
        df, sql, source, used_joins = run_join(paths, names, tuple(joins))
        if source == "auto":
            st.success("No choices were made, so the app joined the tables automatically.")
        with st.expander("View the SQL and the first rows", icon=":material/code:"):
            st.code(sql, language="sql")
            st.dataframe(df.head(10), hide_index=True)

    # --- 2. schema
    with st.container(key="card_step2"):
        guess = ingest.detect_schema(df)
        cols, tag = list(df.columns), hashlib.md5("|".join(df.columns).encode()).hexdigest()[:6]
        holder = st.empty()
        c = st.columns(4)
        with c[0], st.container(key="mint_date"):
            st.markdown(f'{mi("calendar_month", TEAL)} **Date column**', unsafe_allow_html=True)
            date_col = st.selectbox("Date column", cols, index=cols.index(guess.date_col), key=f"date_{tag}",
                                    label_visibility="collapsed")
        with c[1], st.container(key="mint_target"):
            st.markdown(f'{mi("show_chart", TEAL)} **Column to predict**', unsafe_allow_html=True)
            target = st.selectbox("Column to predict", cols, index=cols.index(guess.target_col), key=f"tgt_{tag}",
                                  label_visibility="collapsed")
        others = [x for x in cols if x not in (date_col, target)]
        with c[2], st.container(key="mint_series"):
            st.markdown(f'{mi("account_tree", TEAL)} **Series**', unsafe_allow_html=True)
            series = st.multiselect("Series (one forecast per combination)", others,
                                    default=[x for x in guess.series_cols if x in others], key=f"ser_{tag}",
                                    label_visibility="collapsed")
        with c[3], st.container(key="mint_freq"):
            st.markdown(f'{mi("schedule", TEAL)} **Frequency**', unsafe_allow_html=True)
            freq = st.selectbox("Frequency", list(dict.fromkeys([guess.freq] + FREQ_CHOICES)), key=f"freq_{tag}",
                                label_visibility="collapsed")
        agg = st.selectbox("If a series has several rows on the same date, combine them by",
                           ["sum", "mean", "min", "max", "last"])
        schema = ingest.detect_schema(df, date_col, target, series, freq, agg)
        issues = ingest.validate(df, schema)
        n_series = df.groupby(series).ngroups if series else 1
        with holder:
            step(2, "Confirm the columns & frequency", f"Map your business columns to the forecast. "
                 f"This gives {n_series:,} series to forecast.",
                 pill(f"{len(issues)} note(s)", "watch", "error") if issues else pill("Looks good", "good", "check_circle"))
        for issue in issues:
            {"error": st.error, "warning": st.warning}.get(issue.severity, st.info)(issue.detail, icon=":material/warning:")

    # --- 3. fill missing
    with st.container(key="card_step3"):
        holder = st.empty()
        c = st.columns([1.6, 1])
        with c[0], st.container(key="mint_fill"):
            strategy = st.selectbox("Strategy", ingest.FILL_STRATEGIES, help="'auto' picks per series: zero for mostly-zero "
                                    "data, linear for short gaps, seasonal average for long gaps.")
        long, fs = ingest.fill_missing(df, schema, strategy)
        with c[1], st.container(key="white_gaps"):
            st.markdown(f'<div class="fs-mini">Values filled</div><div class="fs-big">{fs.n_filled:,}'
                        f'<small class="fs-muted"> · {fs.rows_added:,} rows added</small></div>'
                        f'{pill("Healthy dataset", "good", "verified") if fs.n_filled == 0 else pill("Gaps filled", "watch", "healing")}',
                        unsafe_allow_html=True)
        with holder:
            step(3, "Fill missing values", "Forecasting models need a value for every date.",
                 pill("Ready to apply", "good", "task_alt"))
        banner("info", "info", "Impact", fs.text())
        top = long.groupby("unique_id")["y"].sum().abs().nlargest(3).index.tolist()
        st.plotly_chart(line_chart(long, top, "Largest series after filling"))

    # --- save bar
    with st.container(key="card_save"):
        c = st.columns([2.2, 1], vertical_alignment="center")
        c[0].markdown(f'{mi("task_alt", TEAL)} <b>All 3 steps ready.</b> <span class="fs-muted">Saving never overwrites: '
                      f'it creates version v{len(versions) + 1}, or reuses an identical earlier one.</span>',
                      unsafe_allow_html=True)
        save = c[1].button("Save prepared dataset", type="primary", icon=":material/save:", width="stretch")
    if save:
        params = {"sources": sorted(str(d.id) for d in chosen), "joins": used_joins,
                  "schema": dataclasses.asdict(schema), "strategy": strategy}
        phash = hashlib.sha256(json.dumps(params, sort_keys=True, default=str).encode()).hexdigest()
        sf = storage.upload_df(long, ctx.ws.id, store.workspace_usage_bytes(ctx.ws.id))
        ds, created = store.save_dataset(
            ctx.ws.id, primary.name, "prepared", sf.content_hash, sf.path, sf.size_bytes, sf.n_rows, ctx.user.user_id,
            parent_id=primary.id, source_ids=[d.id for d in chosen], params_hash=phash, params=params,
            schema_json=dataclasses.asdict(schema), fill_summary=dataclasses.asdict(fs), join_sql=sql)
        store.release_lease(primary.id, ctx.user.user_id)
        S.pop("lease_ds", None)
        st.success(f"Saved as version {ds.version}." if created else
                   f"These exact settings were already saved (version {ds.version}); nothing new was created.")


# ======================================================================================= Diagnostics
def _bars(vals: list, band, title: str) -> go.Figure:
    colours = [TEAL if band and abs(v or 0) > band else "#9FB3B0" for v in vals]
    fig = go.Figure(go.Bar(x=list(range(len(vals))), y=[v or 0 for v in vals], marker_color=colours))
    if band:
        fig.add_hline(y=band, line_dash="dash", line_color="#94A3B8", annotation_text="+95%", annotation_font_color=SLATE)
        fig.add_hline(y=-band, line_dash="dash", line_color="#94A3B8", annotation_text="−95%", annotation_font_color=SLATE)
    return styled(fig, 280, title).update_layout(hovermode="closest", xaxis_title="lag")


def page_diagnostics(ctx: Ctx):
    head, pick = st.columns([1.6, 1], vertical_alignment="bottom")
    with pick:
        ds = pick_dataset(ctx)
    page_header("Diagnostics", f"{ds.name} v{ds.version}" if ds else "", where=head)
    if ds is None:
        return
    season = int(ds.schema_json["season_length"])
    freq = ds.schema_json.get("freq", "D")
    diag = diagnose(ds.storage_path, season)
    summ = diag["summary"]
    n = max(summ["n_series_diagnosed"], 1)
    share = {k: summ[k] / n for k in ("n_strong_seasonality", "n_non_stationary", "n_with_outliers", "n_intermittent")}
    kpis([{"icon": "monitoring", "label": "Series count", "value": summ["n_series_total"], "tone": "mint", "tag": "Ready",
           "foot": f"{summ['n_series_diagnosed']} diagnosed", "foot_icon": "check_circle"},
          {"icon": "autorenew", "label": "Strong seasonality", "value": summ["n_strong_seasonality"], "unit": f"/ {n}",
           "tone": "sky", "tag": f"{share['n_strong_seasonality']:.0%}", "foot": f"season length {season}", "foot_icon": "schedule"},
          {"icon": "bolt", "label": "Non-stationary", "value": summ["n_non_stationary"], "unit": f"/ {n}", "tone": "lavender",
           "tag": "Stable" if share["n_non_stationary"] < .3 else "Drifting",
           "foot": "level drifts over time" if summ["n_non_stationary"] else "levels are steady", "foot_icon": "show_chart"},
          {"icon": "warning", "label": "With outliers", "value": summ["n_with_outliers"], "unit": "series", "tone": "peach",
           "tag": "Watch" if share["n_with_outliers"] > .3 else "Few", "foot": "spikes or drops", "foot_icon": "flag"},
          {"icon": "exposure_zero", "label": "Mostly zeros", "value": summ["n_intermittent"], "unit": "series", "tone": "rose",
           "tag": "Risk" if share["n_intermittent"] > .3 else "Fine", "foot": "intermittent demand", "foot_icon": "inventory_2"}])

    hist = load_df(ds.storage_path)
    if not ctx.technical:
        top = hist.groupby("unique_id")["y"].sum().abs().nlargest(3).index.tolist()
        plot = hist[hist["unique_id"].isin(top)]
        title = "Your three largest series"
        if freq in ("D", "h", "H"):                     # daily/hourly noise -> weekly totals read more easily
            plot = plot.set_index("ds").groupby("unique_id")["y"].resample("W").sum().reset_index()
            pos = plot.groupby("unique_id").cumcount()
            plot = plot[(pos > 0) & (pos < plot.groupby("unique_id")["ds"].transform("size") - 1)]   # drop partial edge weeks
            title += " (weekly totals)"
        with st.container(key="card_hist"):
            st.markdown(card_head(title, f"{len(hist):,} data points across {summ['n_series_total']} series",
                                  pill("Three largest", "brand")), unsafe_allow_html=True)
            fig = line_chart(plot, top)
            fig.update_traces(line={"width": 2.5})
            st.plotly_chart(fig)
            st.markdown(f'{pill(f"Frequency: {freq}", "neutral", "event")} {pill(f"Season length: {season}", "neutral", "autorenew")}',
                        unsafe_allow_html=True)

        facts = [("event_repeat", "lavender", "Repeating pattern",
                  f"{summ['n_strong_seasonality']} of {n} series repeat a clear cycle, which seasonal models use well.",
                  "good" if share["n_strong_seasonality"] >= .5 else "info",
                  "Good" if share["n_strong_seasonality"] >= .5 else "Some"),
                 ("trending_up", "mint", "Stable level",
                  f"{n - summ['n_non_stationary']} of {n} series keep a steady level; drifting ones need trend-aware models.",
                  "good" if share["n_non_stationary"] < .3 else "watch", "Good" if share["n_non_stationary"] < .3 else "Watch"),
                 ("bolt", "peach", "Unusual spikes",
                  f"{summ['n_with_outliers']} of {n} series have spikes or drops (promotions, holidays, data errors).",
                  "watch" if share["n_with_outliers"] > .3 else "good", "Watch" if share["n_with_outliers"] > .3 else "Good"),
                 ("shopping_cart", "rose", "Mostly zeros",
                  f"{summ['n_intermittent']} of {n} series are mostly zeros, which most models forecast poorly.",
                  "risk" if share["n_intermittent"] > .3 else "good", "Risk" if share["n_intermittent"] > .3 else "Good")]
        lc, rc = st.columns([1.35, 1], gap="large")
        with lc:
            body = "".join(f'<div class="fs-insight" style="background:{TONES[t][0]}">{mi(i, TONES[t][2])}<div style="flex:1">'
                           f'<b>{esc(title)}</b> <span style="float:right">{pill(lbl, tone)}</span><p>{esc(text)}</p></div></div>'
                           for i, t, title, text, tone, lbl in facts)
            st.markdown(f'<div class="fs-card"><div class="fs-eyebrow">Executive synthesis</div>'
                        f'{card_head("In short: what this means for your forecast")}{body}</div>', unsafe_allow_html=True)
        with rc, st.container(key="mint_ai"):
            client = ai_client_or_notice()
            if client and st.button("Explain in plain language", type="primary", icon=":material/auto_awesome:",
                                    width="stretch"):
                S[f"verdicts_{ds.id}"] = llm.narrate_diagnostics(summ, client)
            res = S.get(f"verdicts_{ds.id}")
            if res:
                colours = {"good": "#12B76A", "watch": "#F79009", "risk": "#F04438"}
                for c in res["cards"]:
                    st.markdown(f'<div class="fs-card" style="padding:1rem 1.1rem;border-left:5px solid {colours[c["verdict"]]};'
                                f'border-radius:18px;margin-bottom:.7rem"><b style="color:{NAVY}">{esc(c["headline"])}</b> '
                                f'{pill(c["verdict"], c["verdict"])}<p class="fs-muted" style="margin:.3rem 0">'
                                f'{esc(c["explanation"])}</p><span style="color:{TEAL};font-size:.82rem;font-weight:700">'
                                f'{mi("arrow_forward", TEAL, 16)} {esc(c.get("action", ""))}</span></div>', unsafe_allow_html=True)
            elif client:
                st.markdown('<p class="fs-muted">The AI reads the numbers above and writes short verdict cards with a '
                            'next step for each.</p>', unsafe_allow_html=True)
            show_disclaimer()
        return

    with st.container(key="card_tech"):
        uid = st.selectbox("Series", list(diag["series"]))
        d = diag["series"][uid]
        st.plotly_chart(line_chart(hist, [uid], f"Series {uid}"))
        ac = d["autocorr"]
        c1, c2 = st.columns(2)
        c1.plotly_chart(_bars(ac["acf"], ac["band"], "Autocorrelation (ACF)"))
        c2.plotly_chart(_bars(ac["pacf"], ac["band"], "Partial autocorrelation (PACF)"))
        c = st.columns(3)
        facts = {"Stationarity": d["stationarity"], "Seasonality": d["seasonality"],
                 "Trend & outliers": {**d["trend"], **{k: v for k, v in d["outliers"].items() if k != "indices"}}}
        for col, (title, value) in zip(c, facts.items()):
            col.markdown(f"**{title}**")
            col.json(value, expanded=False)


# ======================================================================================= Models
def render_run(ctx: Ctx, run_id):
    """Winner tiles, leaderboard, accuracy-vs-cost chart, confidence and the optional AI recommendation of one run."""
    saved = store.get_run(run_id)
    run, lb = saved["run"], saved["leaderboard"]
    cfg = run.config or {}
    conf = cfg.get("confidence", "?")
    table = lb.rename(columns={"mase": "MASE", "dir_acc": "DirAcc", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE"})
    snaive = table.loc[table["model"] == "SeasonalNaive", "MASE"]
    lift = (1 - run.best_mase / snaive.iloc[0]) * 100 if len(snaive) and snaive.iloc[0] else None
    beat = int(table["beats_baseline"].fillna(False).astype(bool).sum()) if "beats_baseline" in table else 0
    reasons = cfg.get("reasons", [])
    kpis([{"icon": "emoji_events", "label": "Best model", "value": run.best_model, "tone": "sun", "tag": "Winner",
           "foot": "lowest error; ties go to the faster model", "foot_icon": "check_circle"},
          {"icon": "my_location", "label": "Error (MASE)", "value": f"{run.best_mase:.2f}", "tone": "mint",
           "tag": "Lower is better", "foot": f"{lift:+.0f}% vs seasonal naive" if lift is not None else None,
           "foot_tone": "up" if lift and lift > 0 else "down", "foot_icon": "trending_up" if lift and lift > 0 else "trending_down"},
          {"icon": "verified_user", "label": "Confidence", "value": conf,
           "tone": {"High": "sky", "Medium": "peach", "Low": "rose"}.get(conf, "sky"), "tag": "Rule-based",
           "foot": reasons[0][:60] if reasons else None, "foot_icon": "insights"},
          {"icon": "leaderboard", "label": "Models compared", "value": len(table), "unit": "models", "tone": "lavender",
           "tag": f"{run.n_windows} windows", "foot": f"{beat} beat the baselines", "foot_icon": "check_circle"}])
    with st.expander("Why this confidence?", icon=":material/fact_check:"):
        st.markdown("".join(reason_html(r) for r in reasons), unsafe_allow_html=True)
    if cfg.get("failures"):
        st.warning("Some models could not run: " + "; ".join(f"{k} ({v})" for k, v in cfg["failures"].items()))
    if cfg.get("dropped_series"):
        st.warning(f"{len(cfg['dropped_series'])} series were too short to test and were left out.")

    lc, rc = st.columns([1.9, 1], gap="large")
    with lc:
        best = table["MASE"].min()
        lines = ['<div class="hd"><div>Rank</div><div>Model & tier</div><div>Status</div><div>Test error (MASE)</div>'
                 '<div>Direction</div><div>Lift vs SNaive</div></div>']
        for i, rec in enumerate(table.sort_values("MASE").itertuples(index=False)):
            beats = bool(getattr(rec, "beats_baseline", False))
            rank_bg = ["#FFE7A3", "#E2E8F0", "#FFE4C2"][i] if i < 3 else "#F1F5F9"
            status = (pill("Chosen", "winner", "star") if rec.model == run.best_model else "") + \
                     (pill("Beats baselines", "brand") if beats else
                      pill("Benchmark", "neutral") if rec.tier == "baseline" else pill("Below baseline", "risk"))
            colour = TEAL if beats else "#56637F" if rec.tier == "baseline" else "#F04438"
            width = int(100 * best / rec.MASE) if rec.MASE else 0
            lift_v = getattr(rec, "lift_vs_snaive", None)
            lift_html = (f'<span class="{"fs-up" if lift_v > 0 else "fs-down" if lift_v < 0 else ""}">'
                         f'{"↗" if lift_v > 0 else "↘" if lift_v < 0 else ""} {lift_v:+.0f}%</span>'
                         if lift_v is not None and pd.notna(lift_v) else "–")
            diracc = getattr(rec, "DirAcc", None)
            lines.append(f'<div class="ln"><div class="rank" style="background:{rank_bg}">{i + 1}</div>'
                         f'<div class="nm"><b>{esc(rec.model)}</b><span>{esc(TIER_LABEL.get(rec.tier, rec.tier))}</span></div>'
                         f'<div>{status}</div><div><span class="num">{rec.MASE:.3f}</span><div class="bar">'
                         f'<div style="width:{width}%;background:{colour}"></div></div></div>'
                         f'<div class="num">{f"{diracc:.0f}%" if diracc is not None and pd.notna(diracc) else "–"}</div>'
                         f'<div>{lift_html}</div></div>')
        card("Leaderboard: out-of-sample error on past data", f'<div class="fs-lb">{"".join(lines)}</div>',
             sub="Lower MASE is better. Below 1.0 means better than repeating last season.",
             right_html=pill(f"{run.horizon}-step horizon", "neutral"))
        if ctx.technical:
            full = ["rank", "model", "tier", "MASE", "MAE", "RMSE", "MAPE", "DirAcc", "lift_vs_snaive", "fit_seconds",
                    "peak_ram_mb", "size_kb", "n_params"]
            st.dataframe(table[[c for c in full if c in table.columns]], hide_index=True)
    with rc:
        with st.container(key="card_cost"):
            st.markdown(card_head("Accuracy vs cost", "Fit time vs error; bottom-left is best", pill("Trade-off", "brand")),
                        unsafe_allow_html=True)
            fig = go.Figure()
            for j, (tier, g) in enumerate(table.groupby("tier")):
                fig.add_scatter(x=g["fit_seconds"], y=g["MASE"], mode="markers", name=TIER_LABEL.get(tier, tier),
                                text=g["model"], hovertemplate="%{text}<br>%{x:.2f}s · MASE %{y:.3f}<extra></extra>",
                                marker={"size": 12, "color": {"baseline": "#56637F", "classical": TEAL, "ml": "#8B5CF6"}
                                        .get(tier, PALETTE[j]), "line": {"width": 1.5, "color": "#fff"}})
            win = table[table["model"] == run.best_model]
            fig.add_scatter(x=win["fit_seconds"], y=win["MASE"], mode="markers+text", text=["★ " + run.best_model],
                            textposition="top center", marker={"size": 18, "color": YELLOW, "line": {"width": 2, "color": NAVY}},
                            showlegend=False, hoverinfo="skip")
            styled(fig, 300).update_layout(xaxis_type="log", xaxis_title="fit seconds (log)", yaxis_title="MASE",
                                           hovermode="closest")
            st.plotly_chart(fig)
        with st.container(key="mint_rec"):
            st.markdown(f'{mi("check_circle", TEAL)} <b style="color:{NAVY}">{esc(run.best_model)} is recommended</b>'
                        f'<p class="fs-muted">{esc(reasons[0]) if reasons else ""}</p>', unsafe_allow_html=True)
            client = get_llm()
            if client and st.button("Write a recommendation", key=f"btn_rec_{run_id}", icon=":material/auto_awesome:",
                                    width="stretch"):
                S[f"rec_{run_id}"] = llm.narrate_leaderboard(table, run.best_model, conf, reasons, client)
            if S.get(f"rec_{run_id}"):
                st.write(S[f"rec_{run_id}"]["text"])
                show_disclaimer()
            st.button("Open the forecast", type="primary", icon=":material/trending_up:", on_click=go_to,
                      args=("Forecast",), key=f"open_fc_{run_id}", width="stretch")

    with st.container(key="mint_guarantee"):
        c = st.columns([3, 1], vertical_alignment="center")
        c[0].markdown(f'{mi("verified_user", TEAL)} <b style="color:{NAVY}">Honest cross-validation.</b> '
                      f'<span class="fs-muted">All {len(table)} models were trained only on data before each cutoff and scored '
                      f'on the same {run.n_windows} rolling windows.</span>', unsafe_allow_html=True)
        c[1].download_button("Export leaderboard (CSV)", table.to_csv(index=False).encode(), "leaderboard.csv",
                             "text/csv", icon=":material/download:", width="stretch")
    st.caption(MASE_HELP + " Direction = how often the model gets up/down right.")


def page_models(ctx: Ctx):
    head, ctl = st.columns([1.45, 1], vertical_alignment="center")
    page_header("Models", "Cross-validation", where=head)
    with ctl, st.container(key="mint_ctl"):
        ds = pick_dataset(ctx)
        if ds is None:
            return
        c = st.columns(2)
        horizon = c[0].number_input("Forecast horizon (steps)", 1, 365, 14)
        windows = c[1].slider("Backtest windows", 1, 6, 3,
                              help="More windows = a more trustworthy score, but slower. Each window re-trains every model.")

    chosen = []
    with st.container(key="card_pick"):
        st.markdown(card_head("Select models for the tournament",
                              "Simple baselines always run, so every model has to prove it beats them."),
                    unsafe_allow_html=True)
        tiers = [("baseline", "Baselines", "Required", "watch", "mint", "Always included for honest benchmarking."),
                 ("classical", "Classical", "Statistical", "brand", "sky", "Exponential smoothing, ARIMA and Theta."),
                 ("ml", "Machine learning", "Tabular", "ai", "lav", "Lag and calendar features, one global model."),
                 ("deep", "Deep learning", "Coming soon", "neutral", "gray", "Neural forecasters, planned for v2.")]
        cols = st.columns(4)
        for col, (tier, title, badge, tone, colour, desc) in zip(cols, tiers):
            with col, st.container(key=f"{colour}_tier_{tier}", height=410, border=False):
                st.markdown(f'<b style="color:{NAVY};font-size:1.05rem">{title}</b> {pill(badge, tone)}'
                            f'<p class="fs-muted" style="margin:.4rem 0 .6rem 0">{desc}</p>', unsafe_allow_html=True)
                n = 0
                for name, (t, available, help_text) in models.CATALOG.items():
                    if t != tier:
                        continue
                    if st.checkbox(name + ("" if available else " (coming soon)"), value=name in models.DEFAULT_MODELS,
                                   disabled=tier == "baseline" or not available, help=help_text, key=f"m_{name}") and available:
                        chosen.append(name)
                        n += 1
                st.markdown(f'<p class="fs-mini" style="margin-top:.6rem">'
                            f'{"4 active baselines" if tier == "baseline" else f"{n} selected"}</p>', unsafe_allow_html=True)

    with st.container(key="mint_run"):
        c = st.columns([1, 2.6], vertical_alignment="center")
        if not ctx.can("editor"):
            c[1].info("Running models needs the editor role.")
            run_clicked = False
        else:
            run_clicked = c[0].button("Run backtest", type="primary", icon=":material/play_arrow:", width="stretch")
            c[1].markdown(f'<span class="fs-muted">{len(set(chosen) | set(models.BASELINES))} models × {windows} windows. Every model is trained '
                          f'only on data before each cutoff.</span>', unsafe_allow_html=True)
        if run_clicked:
            bar = c[1].progress(0.0, text="Starting...")
            out = pipeline.run_forecast_job(
                ctx.ws.id, ctx.user.user_id, ds.id, int(horizon), windows, chosen,
                progress=lambda done, total, name: bar.progress(done / total, text=f"{name} ({done}/{total})"))
            bar.progress(1.0, text="Completed")
            S["last_run"] = str(out["run_id"])

    shown = S.get("last_run")
    if not shown:                                          # nothing run in this session: show the latest saved run
        earlier = store.list_runs(ctx.ws.id, ds.id)
        shown = str(earlier[0].id) if earlier else None
    if shown:
        st.write("")
        render_run(ctx, shown)


# ======================================================================================= Forecast
def page_forecast(ctx: Ctx):
    runs = store.list_runs(ctx.ws.id)
    head, ctl = st.columns([1.3, 1], vertical_alignment="center")
    page_header("Forecast", "Latest run" if runs else "", where=head)
    if not runs:
        st.info("Run a backtest first (Models page).")
        return
    names = {d.id: d.name for d in store.list_datasets(ctx.ws.id)}
    with ctl:
        run = st.selectbox("Run", runs, format_func=lambda r: f"{r.created_at:%d %b %H:%M} · {names.get(r.dataset_id, '?')} · "
                           f"{r.best_model}", label_visibility="collapsed")
        cfg = run.config or {}
        conf = cfg.get("confidence", "?")
        st.markdown(f'{pill("Confidence: " + conf, CONF_TONE.get(conf, "neutral"), "verified")} '
                    f'{pill("Model: " + run.best_model, "winner", "star")}', unsafe_allow_html=True)
        downloads = st.container()
    saved = store.get_run(run.id)
    if not saved:
        st.warning("Could not load run results.")
        return
    fc, ds = saved["forecast"].drop(columns=["model"], errors="ignore"), store.get_dataset(run.dataset_id)
    if ds is None:
        st.warning("The dataset for this run is no longer available.")
        return
    hist = load_df(ds.storage_path)

    # --- what-if scenario
    with st.container(key="mint_scenario"):
        st.markdown(card_head("What-if scenario", "Simulate a promotion, a supply delay or a price change on the forecast "
                              "window. This is arithmetic on the forecast, not a new prediction.",
                              pill("Simulation", "white", "tune")), unsafe_allow_html=True)
        c = st.columns([1.1, 1.2, 1.1])
        d0, d1 = fc["ds"].min().date(), fc["ds"].max().date()
        with c[0], st.container(key="white_impact"):
            pct = st.slider("Change the forecast by (%)", -50, 50, 0)
        with c[1], st.container(key="white_window"):
            w = st.columns(2)
            start = w[0].date_input("From", d0, min_value=d0, max_value=d1)
            end = w[1].date_input("To", d1, min_value=d0, max_value=d1)
        scen, summary = forecast.apply_scenario(fc, pct / 100, start, end)
        with c[2], st.container(key="peach_outcome"):
            st.markdown(f'<div class="fs-mini">Simulated outcome {mi("bolt", "#B45309", 16)}</div>'
                        f'<div style="color:{NAVY};font-weight:700;margin-top:.3rem">Total in the changed window</div>'
                        f'<div class="fs-big" style="color:{"#0E8A55" if summary["delta"] >= 0 else "#D92D20"}">'
                        f'{summary["delta"]:+,.0f} ({summary["delta_pct"]:+.1f}%)</div>'
                        f'<span class="fs-muted">New total: {summary["scenario_total"]:,.0f}</span>', unsafe_allow_html=True)

    total, base_total = scen["yhat"].sum(), fc["yhat"].sum()
    kpis([{"icon": "sell", "label": "Series forecast", "value": fc["unique_id"].nunique(), "unit": "series", "tone": "sky",
           "foot": f"from {names.get(run.dataset_id, '?')}", "foot_icon": "dataset"},
          {"icon": "timelapse", "label": "Horizon", "value": f"{run.horizon} steps", "tone": "mint",
           "foot": f"{d0:%d %b %Y} – {d1:%d %b %Y}", "foot_icon": "date_range"},
          {"icon": "payments", "label": "Forecast total", "value": f"{total:,.0f}", "tone": "peach",
           "foot": f"{(total / base_total - 1) * 100:+.1f}% scenario applied" if pct and base_total else "no scenario applied",
           "foot_tone": "up" if pct > 0 else "down" if pct < 0 else None, "foot_icon": "trending_up"},
          {"icon": "event_available", "label": "Forecast until", "value": f"{d1:%d %b %Y}", "tone": "mint",
           "foot": f"MASE {run.best_mase:.2f} in backtest", "foot_icon": "flag"}])

    top = hist.groupby("unique_id")["y"].sum().abs().nlargest(20).index.tolist()
    shown = st.multiselect("Series to show", sorted(fc["unique_id"].unique()), default=top[:2])
    with st.container(key="card_chart"):
        st.markdown(card_head("Forecast with honest 80% and 95% uncertainty bands",
                              "History, the forecast (dashed) and how wide the realistic range is.",
                              pill(f"Model: {run.best_model}", "brand")), unsafe_allow_html=True)
        fig = go.Figure()
        for i, uid in enumerate(shown):
            colour = PALETTE[i % len(PALETTE)]
            rgb = tuple(int(colour[k:k + 2], 16) for k in (1, 3, 5))
            h = hist[hist["unique_id"] == uid].tail(4 * run.horizon)
            f, s = fc[fc["unique_id"] == uid], scen[scen["unique_id"] == uid]
            for lo, hi, alpha in (("lo95", "hi95", .08), ("lo80", "hi80", .16)):
                if lo in s:
                    fig.add_scatter(x=list(s["ds"]) + list(s["ds"])[::-1], y=list(s[hi]) + list(s[lo])[::-1], fill="toself",
                                    fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},{alpha})", line={"width": 0},
                                    hoverinfo="skip", showlegend=False, legendgroup=str(uid))
            fig.add_scatter(x=h["ds"], y=h["y"], mode="lines", name=f"{uid} history", legendgroup=str(uid),
                            line={"color": colour, "width": 2})
            fig.add_scatter(x=s["ds"], y=s["yhat"], mode="lines", line={"dash": "dash", "color": colour, "width": 2.5},
                            name=f"{uid} forecast", legendgroup=str(uid))
            if pct:
                fig.add_scatter(x=f["ds"], y=f["yhat"], mode="lines", line={"dash": "dot", "color": "#94A3B8"},
                                name=f"{uid} before scenario", legendgroup=str(uid))
        origin = fc["ds"].min()
        fig.add_vline(x=origin, line_dash="dot", line_color="#F04438")
        fig.add_annotation(x=origin, y=1.02, yref="paper", text="FORECAST STARTS", showarrow=False,
                           font={"size": 10, "color": "#D92D20"}, bgcolor="#FEECEB", borderpad=3)
        st.plotly_chart(styled(fig, 460))
        st.markdown(f'{mi("verified", TEAL, 18)} <span class="fs-muted">Backtest error (MASE) '
                    f'<b style="color:{NAVY}">{run.best_mase:.2f}</b> over {run.n_windows} windows · darker band = 80%, '
                    f'lighter band = 95% of outcomes expected inside</span> '
                    + (pill(f"Active simulation ({pct:+d}%)", "winner") if pct else ""), unsafe_allow_html=True)

    reasons = cfg.get("reasons", [])
    if reasons:
        body = "".join(reason_html(r) for r in reasons)
        card("Why this confidence", body, "Plain-language checks behind the confidence label.",
             pill(conf, CONF_TONE.get(conf, "neutral")))

    fill_text = ""
    if ds.fill_summary:
        try:
            fs = ds.fill_summary if isinstance(ds.fill_summary, dict) else json.loads(ds.fill_summary)
            fill_text = ingest.FillSummary(**fs).text()
        except Exception:                                                # noqa: BLE001 - optional text only
            fill_text = ""
    html_doc = ""
    try:
        html_doc = report.html_report({
            "title": f"Forecast: {ds.name}", "dataset_name": ds.name, "history": hist, "forecast": scen,
            "leaderboard": saved["leaderboard"].rename(columns={"mase": "MASE", "mae": "MAE", "rmse": "RMSE",
                                                                "mape": "MAPE", "dir_acc": "DirAcc"}),
            "best_model": run.best_model, "horizon": run.horizon, "confidence": conf, "reasons": reasons,
            "scenario": summary if pct else None, "fill_text": fill_text, "join_sql": ds.join_sql})
    except Exception as exc:                                              # noqa: BLE001
        logging.warning("Report generation failed: %s", exc)
    with downloads:
        c = st.columns(2)
        c[0].download_button("Download forecast (CSV)", report.forecast_csv(scen), "forecast.csv", "text/csv",
                             icon=":material/download:", width="stretch")
        if html_doc:
            c[1].download_button("Download report (HTML)", html_doc, "forecast_report.html", "text/html",
                                 icon=":material/description:", type="primary", width="stretch")


# ======================================================================================= Ask AI
def _analysis_context(ds) -> llm.AnalysisContext:
    runs = store.list_runs(ds.workspace_id, ds.id)
    base = llm.AnalysisContext(data=load_df(ds.storage_path),
                               diagnostics=diagnose(ds.storage_path, int(ds.schema_json["season_length"])))
    if runs:
        saved = store.get_run(runs[0].id)
        base.leaderboard = saved["leaderboard"].rename(columns={"mase": "MASE", "mae": "MAE", "rmse": "RMSE",
                                                                "mape": "MAPE", "dir_acc": "DirAcc"})
        base.forecast, base.best_model = saved["forecast"].drop(columns=["model"]), runs[0].best_model
        base.confidence = runs[0].config.get("confidence")
    return base


SUGGESTIONS = ["Which model won?", "Largest forecast series?", "How confident should I be?", "Any unusual spikes?"]


def _ask(ctx: Ctx, tid, ds, client, question: str):
    history = chat.context(tid, ctx.user.user_id)
    chat.append(tid, ctx.user.user_id, "user", question)
    with st.spinner("Thinking..."):
        res = llm.answer(question, _analysis_context(ds), history, client)
    chat.append(tid, ctx.user.user_id, "assistant", res["answer"], res["tools_used"])
    st.rerun()


def page_ask(ctx: Ctx):
    head, side = st.columns([1.6, 1], vertical_alignment="center")
    page_header("Ask AI", "Natural-language queries", where=head)
    client = ai_client_or_notice()
    with side:
        ds = pick_dataset(ctx, key="ask_ds")
    if ds is None or client is None:
        return
    runs = store.list_runs(ctx.ws.id, ds.id)
    threads = chat.list_threads(ctx.ws.id, ctx.user.user_id)

    with st.container(key="mint_threads"):
        c = st.columns([2.2, 1, 1.8], vertical_alignment="center")
        labels = {t["id"]: f"{t['title']}" + ("" if t["mine"] else f"  (shared by {t['owner']})") for t in threads}
        tid = c[0].selectbox("Conversation", [t["id"] for t in threads], format_func=lambda i: labels[i],
                             label_visibility="collapsed") if threads else None
        if c[1].button("New chat", type="primary", icon=":material/add:", width="stretch"):
            S["thread_new"] = str(chat.new_thread(ctx.ws.id, ctx.user.user_id).id)
            st.rerun()
        if S.get("thread_new") and S["thread_new"] in {str(t["id"]) for t in threads}:
            tid = next(t["id"] for t in threads if str(t["id"]) == S.pop("thread_new"))
        thread = next((t for t in threads if t["id"] == tid), None)
        if thread and thread["mine"]:
            shared = c[2].toggle("Share with the workspace (read-only)", value=thread["shared"],
                                 key=f"share_{tid}")
            if shared != thread["shared"]:
                chat.set_shared(tid, ctx.user.user_id, shared)
    if thread is None:
        banner("forum", "info", "No conversation yet", "Start a new chat to ask about your data, models or forecast.")
        return
    if not thread["mine"]:
        banner("group", "ai", f"Shared thread from {thread['owner']}",
               "Read-only: only its owner can add messages. Start your own chat to ask follow-up questions.")

    for i, m in enumerate(chat.messages(tid, ctx.user.user_id)):
        if m["role"] == "user":
            _, bubble = st.columns([1, 2.2])
            with bubble, st.container(key=f"mint_q{i}"):
                st.markdown(m["content"])
                st.markdown(f'<div class="fs-muted" style="text-align:right;font-size:.75rem">'
                            f'{esc(thread["owner"])} · {m["created_at"]:%d %b, %H:%M}</div>', unsafe_allow_html=True)
        else:
            bubble, _ = st.columns([3, 0.4])
            with bubble, st.container(key=f"card_a{i}"):
                n = len(m["tools_used"])
                tool_suffix = "s" if n != 1 else ""
                tool_pill = pill(f"{n} tool call{tool_suffix}", "ai") if n else ""
                st.markdown(f'<div style="display:flex;gap:.6rem;align-items:center;margin-bottom:.4rem">'
                            f'<div class="fs-avatar" style="background:#0E9384;width:34px;height:34px">'
                            f'{mi("auto_awesome", "#fff", 18)}</div><b style="color:{NAVY}">ForeSightTS Copilot</b>'
                            f'{tool_pill}</div>',
                            unsafe_allow_html=True)
                st.markdown(m["content"])
                if m["tools_used"]:
                    with st.expander(f"Sources & tools executed ({n})", icon=":material/fact_check:"):
                        for t in m["tools_used"]:
                            st.code(f"{t['tool']}  {t['arguments']}", language="json")
                show_disclaimer()

    if not thread["mine"]:
        st.caption("This chat was shared with you; only its owner can add messages.")
    else:
        st.markdown(f'<span class="fs-mini">{mi("lightbulb", SLATE, 16)} Suggestions</span>', unsafe_allow_html=True)
        cols = st.columns(len(SUGGESTIONS))
        for col, text in zip(cols, SUGGESTIONS):
            if col.button(text, key=f"sug_{text}", width="stretch"):
                _ask(ctx, tid, ds, client, text)
        if question := st.chat_input("Ask about your data, models or forecast"):
            _ask(ctx, tid, ds, client, question)

    best = f"{runs[0].best_model} (MASE {runs[0].best_mase:.2f})" if runs else "No model run yet"
    st.write("")
    st.markdown('<div class="fs-kpis">' + "".join(
        f'<div class="fs-kpi" style="background:{TONES[t][0]}"><div class="top"><div class="ic" style="background:'
        f'{TONES[t][1]}">{mi(i, TONES[t][2], 22)}</div></div><div class="lb">{esc(lb)}</div>'
        f'<div style="font-weight:700;color:{NAVY}">{esc(v)}</div><div class="fs-muted" style="font-size:.8rem">{esc(note)}</div></div>'
        for i, t, lb, v, note in [
            ("database", "mint", "Grounding source", f"{ds.name} v{ds.version}", f"{ds.n_rows:,} rows the AI may read"),
            ("emoji_events", "sun", "Best estimator", best, "from the latest backtest of this dataset"),
            ("lock", "lavender", "Read-only tools", "4 tools, at most 4 calls",
             "SQL is a single SELECT on a locked copy; nothing can be changed")]) + "</div>", unsafe_allow_html=True)


# ======================================================================================= History
def page_history(ctx: Ctx):
    datasets = store.list_datasets(ctx.ws.id)
    runs = store.list_runs(ctx.ws.id)
    head, side = st.columns([1.8, 1], vertical_alignment="center")
    page_header("History", "Version tracking", where=head)
    n_versions = sum(d.kind == "prepared" for d in datasets)
    runs_suffix = "s" if len(runs) != 1 else ""
    vers_suffix = "s" if n_versions != 1 else ""
    pill_runs = pill(f"{len(runs)} model run{runs_suffix}", "brand", "science")
    pill_vers = pill(f"{n_versions} version{vers_suffix}", "info", "layers")
    side.markdown(f'<div style="display:flex;gap:.6rem;justify-content:flex-end">'
                  f'{pill_runs}{pill_vers}'
                  f'</div>', unsafe_allow_html=True)
    who = people(ctx)
    names = {d.id: f"{d.name} v{d.version}" if d.kind == "prepared" else d.name for d in datasets}
    events = workspace.history(ctx.ws.id, ctx.user.user_id, limit=200)

    with st.container(key="mint_filters"):
        c = st.columns([1.6, 2.2, 1, 1.1], vertical_alignment="center")
        query = c[0].text_input("Search", placeholder="Search people, models, datasets",
                                label_visibility="collapsed").strip().lower()
        kind = c[1].segmented_control("Show", ["All activity", "Model runs", "Data pipeline"], default="All activity",
                                      label_visibility="collapsed") or "All activity"
        days = c[2].selectbox("Period", [7, 30, 90, 3650], index=1, label_visibility="collapsed",
                              format_func=lambda d: "All time" if d > 365 else f"Last {d} days")
        since = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
        audit = pd.DataFrame([{**e, "at": e["at"].strftime("%Y-%m-%d %H:%M")} for e in events])
        c[3].download_button("Export audit log", audit.to_csv(index=False).encode() if len(audit) else b"",
                             "audit_log.csv", "text/csv", icon=":material/download:", width="stretch")

    def keep(text: str, when) -> bool:
        return pd.Timestamp(when) >= since and (not query or query in text.lower())

    lc, rc = st.columns([1, 1.15], gap="large")
    if kind in ("All activity", "Model runs"):
        with lc:
            lines = []
            for r in runs:
                cfg = r.config or {}
                text = f"{r.best_model} {names.get(r.dataset_id, '')} {who.get(str(r.run_by), '')}"
                if not keep(text, r.created_at):
                    continue
                conf = cfg.get("confidence", "?")
                lines.append(
                    f'<div class="fs-insight" style="background:#F4FAF9;flex-direction:column;gap:.3rem">'
                    f'<div style="display:flex;justify-content:space-between"><b>{esc(r.best_model)} on '
                    f'{esc(names.get(r.dataset_id, "(deleted)"))}</b><span class="fs-muted" style="font-size:.78rem">'
                    f'{r.created_at:%d %b, %H:%M}</span></div><span class="fs-muted" style="font-size:.82rem">'
                    f'by {esc(who.get(str(r.run_by), "?"))} · {r.horizon}-step horizon · {r.n_windows} windows · '
                    f'{len(cfg.get("models", []))} models</span><div>{pill("Confidence: " + conf, CONF_TONE.get(conf, "neutral"))} '
                    f'{pill(f"MASE {r.best_mase:.2f}", "neutral")} {pill("Completed", "good", "check_circle")}</div></div>')
            card("Model runs & backtests", "".join(lines) or '<p class="fs-muted">Nothing matches.</p>',
                 "Every tournament and its result, newest first.", pill(len(lines), "brand"))
    if kind in ("All activity", "Data pipeline"):
        with (rc if kind == "All activity" else lc):
            lines = []
            for i, e in enumerate(events):
                if "backtest" in e["what"] and kind == "All activity":
                    continue                                      # runs are already in the left column
                if kind == "Data pipeline" and "backtest" in e["what"]:
                    continue
                if not keep(f"{e['who']} {e['what']}", e["at"]):
                    continue
                tone = "good" if "prepared" in e["what"] else "info"
                lines.append(f'<div class="fs-row">{avatar(e["who"], i)}<div class="main"><div class="t" '
                             f'style="white-space:normal">{esc(e["who"])} <span style="font-weight:500;color:{SLATE}">'
                             f'{esc(e["what"])}</span></div><div class="s">{pill("Prepared" if tone == "good" else "Upload", tone)}'
                             f'</div></div><div class="r">{e["at"]:%d %b, %H:%M}</div></div>')
            card("Workspace activity log", "".join(lines) or '<p class="fs-muted">Nothing matches.</p>',
                 "Uploads and prepared versions, with who did them.")


# ======================================================================================= Members
def page_members(ctx: Ctx):
    is_owner = ctx.can("owner")
    members = workspace.members(ctx.ws.id, ctx.user.user_id)
    head, side = st.columns([1.8, 1], vertical_alignment="center")
    page_header("Members", "Access & team", where=head)
    n_owner = sum(m["role"] == "owner" for m in members)
    side.markdown(f'<div style="display:flex;gap:.6rem;justify-content:flex-end">{pill(f"{len(members)} members", "brand", "group")}'
                  f'{pill(f"{n_owner} owner(s)", "winner", "shield_person")}</div>', unsafe_allow_html=True)

    with st.container(key="card_members"):
        st.markdown(card_head("Active members", "Roles: viewers read and ask AI; editors also upload, prepare and run "
                              "models; owners also manage people, export and delete."), unsafe_allow_html=True)
        st.markdown('<div class="fs-lb"><div class="hd" style="grid-template-columns:2.4fr 1fr 1.6fr .9fr 1fr">'
                    '<div>Member</div><div>Joined</div><div>Role</div><div>Status</div><div>Actions</div></div></div>',
                    unsafe_allow_html=True)
        for i, m in enumerate(members):
            me = str(m["user_id"]) == str(ctx.user.user_id)
            c = st.columns([2.4, 1, 1.6, .9, 1], vertical_alignment="center")
            c[0].markdown(f'<div class="fs-row" style="padding:.3rem 0">{avatar(m["display_name"], i)}<div class="main">'
                          f'<div class="t">{esc(m["display_name"])} {pill("You", "neutral") if me else ""}</div>'
                          f'<div class="s">{esc(m["email"] or "")}</div></div></div>', unsafe_allow_html=True)
            c[1].markdown(f'<span class="fs-muted">{m["joined_at"]:%b %Y}</span>', unsafe_allow_html=True)
            if is_owner:
                role = c[2].selectbox("Role", list(workspace.ROLES), index=list(workspace.ROLES).index(m["role"]),
                                      key=f"role_{m['user_id']}", label_visibility="collapsed")
                if role != m["role"]:
                    workspace.set_role(ctx.ws.id, ctx.user.user_id, m["user_id"], role)
                    st.rerun()
            else:
                c[2].markdown(pill(m["role"].title(), "winner" if m["role"] == "owner" else "brand"), unsafe_allow_html=True)
            c[3].markdown(pill("Active", "good"), unsafe_allow_html=True)
            if is_owner and not me and c[4].button("Remove", key=f"rm_{m['user_id']}", icon=":material/person_remove:"):
                workspace.remove_member(ctx.ws.id, ctx.user.user_id, m["user_id"])
                st.rerun()
            if is_owner and me:
                c[4].markdown('<span class="fs-muted">Protected</span>', unsafe_allow_html=True)

    if not is_owner:
        with st.container(key="card_leave"):
            st.markdown(card_head("Leave this workspace", "You lose access immediately; an owner can invite you again."),
                        unsafe_allow_html=True)
            if st.button("Leave this workspace", icon=":material/logout:"):
                workspace.remove_member(ctx.ws.id, ctx.user.user_id, ctx.user.user_id)
                S.pop("ws_id", None)
                st.rerun()
        return

    lc, rc = st.columns(2, gap="large")
    with lc, st.container(key="card_invite"):
        st.markdown(card_head("Invite new teammates", "Share this code; they choose Join a team after signing in.",
                              pill("Join code", "brand", "key")), unsafe_allow_html=True)
        st.code(ctx.ws.code, language=None)
        if st.button("Replace the code (old one stops working)", icon=":material/autorenew:"):
            workspace.rotate_code(ctx.ws.id, ctx.user.user_id)
            st.rerun()
        default = st.selectbox("New members start as", ["viewer", "editor"],
                               index=["viewer", "editor"].index(ctx.ws.default_role),
                               format_func=lambda r: {"viewer": "Viewer: read, download, ask AI",
                                                      "editor": "Editor: also upload, prepare, run models"}[r])
        if default != ctx.ws.default_role:
            workspace.set_default_role(ctx.ws.id, ctx.user.user_id, default)
            st.rerun()
    with rc, st.container(key="card_backup"):
        st.markdown(card_head("Workspace backup & data export",
                              "The free database has no automatic backups. Download everything now and then: "
                              "dataset Parquet files plus CSVs of runs, metrics, forecasts and chats.",
                              pill("Owner only", "winner")), unsafe_allow_html=True)
        datasets = store.list_datasets(ctx.ws.id)
        st.markdown(f'<div class="fs-insight" style="background:#F4FAF9">{mi("inventory_2", TEAL)}<div><p style="margin:0">'
                    f'{len(datasets)} dataset file(s) · {len(store.list_runs(ctx.ws.id))} model run(s) · '
                    f'{fmt_bytes(store.workspace_usage_bytes(ctx.ws.id))} stored</p></div></div>', unsafe_allow_html=True)
        c = st.columns(2)
        if c[0].button("Prepare export", icon=":material/inventory:", width="stretch"):
            S["export"] = workspace.export(ctx.ws.id, ctx.user.user_id)
        if S.get("export"):
            c[1].download_button("Download workspace (.zip)", S["export"], f"{ctx.ws.name}.zip", "application/zip",
                                 type="primary", icon=":material/download:", width="stretch")

    with st.container(key="rose_danger"):
        st.markdown(f'<div class="fs-card-h"><div><h4 style="color:#B42318">{mi("warning", "#D92D20", 22)} Danger zone: '
                    f'delete workspace</h4><p>Deletes every dataset, version, model run, forecast and chat in '
                    f'<b>{esc(ctx.ws.name)}</b>. This cannot be undone.</p></div></div>', unsafe_allow_html=True)
        typed = st.text_input(f"Type the workspace name ({ctx.ws.name}) to delete everything in it")
        if typed == ctx.ws.name and st.button("Delete workspace permanently", icon=":material/delete_forever:"):
            workspace.delete(ctx.ws.id, ctx.user.user_id)
            S.pop("ws_id", None)
            st.rerun()


# ======================================================================================= main
PAGES = {"Datasets": page_datasets, "Prepare": page_prepare, "Diagnostics": page_diagnostics, "Models": page_models,
         "Forecast": page_forecast, "Ask AI": page_ask, "History": page_history, "Members": page_members}


def main():
    apply_style()
    user = login_gate()
    startup()
    ws, role = workspace_gate(user)
    with st.sidebar:
        st.markdown(f'<div class="fs-brand"><div class="logo">{mi("insights")}</div><div><b>ForeSightTS</b>'
                    f'<small>Decision workbench</small></div></div>', unsafe_allow_html=True)
        name = user.name or user.email or "You"
        st.markdown(f'<div class="fs-user">{avatar(name, 0)}<div><div class="name">{esc(name)}</div>'
                    f'<div class="ws">{esc(ws.name)} · {esc(role)}</div></div></div>', unsafe_allow_html=True)
        st.write("")
        mode = st.radio("View", ["Business", "Technical"], horizontal=True, key="mode", label_visibility="collapsed",
                        help="Business: plain-language results. Technical: plots, SQL and cost numbers.")
        page = st.radio("Go to", list(PAGES), label_visibility="collapsed",
                        format_func=lambda p: f":material/{NAV_ICONS[p]}: {p}", key="nav")
        st.write("")
        st.markdown(f'<div class="fs-tip">{mi("lightbulb", "#5E4200", 18)}<span>'
                    + ("Business view explains results in plain words." if mode == "Business" else
                       "Technical view adds ACF plots, SQL and cost numbers.") + '</span></div>', unsafe_allow_html=True)
        if st.button("Switch workspace", icon=":material/swap_horiz:"):
            S.pop("ws_id", None)
            st.rerun()
        if st.button("Sign out", icon=":material/logout:"):
            auth.sign_out(user)
            S.clear()
            st.rerun()
    ctx = Ctx(user, ws, role, mode)
    topbar(ctx)
    try:
        PAGES[page](ctx)
    except EXPECTED_ERRORS as exc:
        st.error(str(exc))


main()
