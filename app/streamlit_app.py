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

st.set_page_config(page_title="ForeSightTS", page_icon="📈", layout="wide")
S = st.session_state
EXPECTED_ERRORS = (PermissionError, LookupError, ValueError, storage.StorageError, llm.LLMError, auth.AuthError,
                   ingest.NeedsUserInput)
FREQ_CHOICES = ["D", "h", "W-SUN", "W-MON", "MS", "ME", "QS"]
MASE_HELP = "MASE: lower is better. 1.0 means 'as good as repeating last season'; 0.7 means 30% fewer errors."

# ======================================================================================= look and feel
# Colour psychology, applied consistently:
#   teal   #0E9384  primary: trust, calm and growth (finance / health dashboards use it for "reliable numbers")
#   navy   #14213D  text: authority and easy reading
#   yellow #FFC24B  highlight: optimism, draws the eye to the ONE thing that matters (best model, main action)
#   green / amber / coral  meaning only: good / watch / risk. Never used for decoration.
#   pastel tiles (mint, sky, lavender, peach, rose): low-stress backgrounds that group facts without shouting
TEAL, TEAL_DARK, NAVY, YELLOW = "#0E9384", "#0B6F65", "#14213D", "#FFC24B"
PALETTE = ["#0E9384", "#3B82F6", "#8B5CF6", "#F59E0B", "#F43F5E", "#10B981", "#06B6D4", "#EC4899"]
TONES = {  # tile background, icon background, accent text
    "mint": ("#E6F7F4", "#BFEDE4", "#0B6F65"), "sky": ("#E8F1FE", "#C7DCFD", "#1D4ED8"),
    "lavender": ("#F1ECFE", "#DCD0FC", "#6D28D9"), "peach": ("#FFF3E2", "#FFDDB0", "#B45309"),
    "rose": ("#FDEDF0", "#FBCFD8", "#BE123C"), "sun": ("#FFF8E1", "#FFE7A3", "#92400E"),
}
PILL = {"good": ("#DCFCE7", "#166534"), "watch": ("#FEF3C7", "#92400E"), "risk": ("#FFE4E6", "#9F1239"),
        "info": ("#E0F2FE", "#075985"), "neutral": ("#F1F5F9", "#334155"), "brand": ("#CCF2EC", "#0B6F65"),
        "ai": ("#EDE9FE", "#5B21B6")}
ICONS = {"Datasets": "🗂️", "Prepare": "🧹", "Diagnostics": "🩺", "Models": "🏁", "Forecast": "🔮",
         "Ask AI": "💬", "History": "🕘", "Members": "👥"}
SUBTITLES = {
    "Datasets": "Upload files, see what is stored and who is working on what.",
    "Prepare": "Join tables, confirm the columns and fill gaps. Every save is a new version.",
    "Diagnostics": "Trend, seasonality, stability and outliers: what kind of data this is.",
    "Models": "Every model is tested on the same past windows, so the comparison is fair.",
    "Forecast": "The best model's forecast, with uncertainty bands and a what-if slider.",
    "Ask AI": "Ask questions about your data and results. Answers show the tools they used.",
    "History": "Who ran what, and when.",
    "Members": "People, roles, invitations and backups.",
}
CONF_TONE = {"High": "good", "Medium": "watch", "Low": "risk"}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, textarea, select {font-family: 'Plus Jakarta Sans', sans-serif;}
#MainMenu, footer, .stAppDeployButton {display: none !important;}
.stApp {background: #D9F0EC;}
h1, h2, h3, h4 {color: #14213D; letter-spacing: -0.02em;}
/* the white rounded main panel */
.stMain .block-container {background: #FFFFFF; border-radius: 28px; max-width: 1280px; width: calc(100% - 2.4rem); margin: 1.2rem auto 2rem auto;
        padding: 2.2rem 2.6rem 3rem 2.6rem; box-shadow: 0 20px 50px rgba(14,147,132,.12);}
/* sidebar: teal, white pill for the current page */
section[data-testid="stSidebar"] {background: #0E9384;}
section[data-testid="stSidebar"] > div {padding-top: .5rem;}
section[data-testid="stSidebar"] * {color: #E9FBF8;}
section[data-testid="stSidebar"] hr {border-color: rgba(255,255,255,.18);}
section[data-testid="stSidebar"] .stButton > button {background: rgba(255,255,255,.10); border: 1px solid rgba(255,255,255,.25);
        width: 100%; border-radius: 12px;}
section[data-testid="stSidebar"] .stButton > button:hover {background: rgba(255,255,255,.2); border-color: #fff;}
.st-key-nav div[role="radiogroup"] {gap: 2px;}
.st-key-nav div[role="radiogroup"] label > div > div:not([data-testid]) {display: none;}
.st-key-nav div[role="radiogroup"] label {width: 100%; padding: .62rem .9rem; border-radius: 14px; margin: 0;}
.st-key-nav div[role="radiogroup"] label:hover {background: rgba(255,255,255,.12);}
.st-key-nav div[role="radiogroup"] label[data-selected="true"] {background: #FFFFFF; box-shadow: 0 6px 16px rgba(0,0,0,.10);}
.st-key-nav div[role="radiogroup"] label[data-selected="true"] p {color: #0E9384 !important; font-weight: 800;}
.st-key-nav p {font-weight: 600; font-size: .98rem;}
.st-key-mode div[role="radiogroup"] {background: rgba(255,255,255,.12); border-radius: 12px; padding: 3px; gap: 0;}
.st-key-mode div[role="radiogroup"] label {flex: 1; justify-content: center; border-radius: 10px; padding: .3rem .4rem; margin: 0;}
.st-key-mode div[role="radiogroup"] label > div > div:not([data-testid]) {display: none;}
.st-key-mode div[role="radiogroup"] label[data-selected="true"] {background: #FFC24B;}
.st-key-mode div[role="radiogroup"] label[data-selected="true"] p {color: #14213D !important; font-weight: 800;}
.fs-brand {display: flex; align-items: center; gap: .55rem; font-size: 1.3rem; font-weight: 800; color: #fff; margin: .3rem 0 1rem 0;}
.fs-brand .logo {width: 36px; height: 36px; border-radius: 11px; background: #FFC24B; display: grid; place-items: center; font-size: 1.1rem;}
.fs-user {display: flex; align-items: center; gap: .7rem; background: rgba(255,255,255,.12); border-radius: 16px; padding: .7rem .8rem;}
.fs-avatar {width: 40px; height: 40px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; flex-shrink: 0;}
.fs-user .name {font-weight: 700; color: #fff; line-height: 1.2;}
.fs-user .ws {font-size: .8rem; opacity: .85;}
.fs-tip {background: #FFF8E1; border-radius: 18px; padding: 1rem; margin-top: .4rem;}
.fs-tip, .fs-tip * {color: #14213D !important;}
.fs-tip b {display: block; margin-bottom: .2rem;}
.fs-tip span {font-size: .84rem; opacity: .8;}
/* page title */
.fs-title {display: flex; justify-content: space-between; align-items: flex-end; margin-bottom: 1.3rem;}
.fs-title h1 {font-size: 2.1rem; font-weight: 800; margin: 0; padding: 0;}
.fs-title p {color: #64748B; margin: .25rem 0 0 0;}
.fs-title .chip {background: #F1F5F9; border-radius: 999px; padding: .4rem .9rem; font-weight: 600; color: #334155; font-size: .85rem; white-space: nowrap;}
/* stat tiles */
.fs-kpis {display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin: .2rem 0 1.2rem 0;}
.fs-kpi {border-radius: 20px; padding: 1.05rem 1.15rem;}
.fs-kpi .ic {width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center; font-size: 1.25rem; margin-bottom: .7rem;}
.fs-kpi .lb {font-size: .85rem; font-weight: 600; color: #475569;}
.fs-kpi .vl {font-size: 1.65rem; font-weight: 800; color: #14213D; line-height: 1.2; margin-top: .1rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.fs-kpi .nt {font-size: .8rem; font-weight: 700; margin-top: .25rem;}
/* pills */
.fs-pill {display: inline-block; padding: .2rem .7rem; border-radius: 999px; font-size: .76rem; font-weight: 700; white-space: nowrap;}
/* cards and list rows */
.fs-card {background: #fff; border: 1px solid #EDF1F5; border-radius: 22px; padding: 1.1rem 1.3rem; margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(20,33,61,.04);}
.fs-card h4 {margin: 0 0 .6rem 0; font-size: 1.08rem; font-weight: 800;}
.fs-row {display: flex; align-items: center; gap: .9rem; padding: .72rem 0; border-top: 1px solid #F1F4F8;}
.fs-row:first-of-type {border-top: none;}
.fs-row .ico {width: 44px; height: 44px; border-radius: 14px; display: grid; place-items: center; font-size: 1.2rem; flex-shrink: 0;}
.fs-row .main {flex: 1; min-width: 0;}
.fs-row .t {font-weight: 700; color: #14213D; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.fs-row .s {font-size: .82rem; color: #64748B;}
.fs-row .r {font-size: .82rem; color: #64748B; text-align: right; white-space: nowrap;}
.fs-rank {width: 34px; height: 34px; border-radius: 50%; display: grid; place-items: center; font-weight: 800; flex-shrink: 0;}
.fs-up {color: #12B76A; font-weight: 800;} .fs-down {color: #F04438; font-weight: 800;}
/* hero banner */
.fs-hero {display: flex; align-items: center; justify-content: space-between; gap: 1rem; border-radius: 26px; padding: 1.6rem 2rem;
        background: linear-gradient(115deg, #E6F7F4 0%, #E8F1FE 55%, #F1ECFE 100%); margin-bottom: 1.3rem; overflow: hidden;}
.fs-hero h2 {font-size: 1.85rem; font-weight: 800; margin: 0 0 .35rem 0; line-height: 1.15;}
.fs-hero p {color: #475569; margin: 0; max-width: 560px;}
.fs-hero svg {flex-shrink: 0;}
/* verdict cards */
.fs-verdict {border-radius: 18px; padding: .95rem 1.1rem; margin-bottom: .7rem; border-left: 6px solid;}
.fs-verdict b {color: #14213D;} .fs-verdict p {margin: .25rem 0 0 0; color: #334155; font-size: .93rem;}
/* streamlit widgets */
.stButton > button, .stDownloadButton > button, .stLinkButton > a, .stFormSubmitButton > button {border-radius: 12px; font-weight: 700;}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stLinkButton > a[kind="primary"] {
        background: #0E9384; border-color: #0E9384; box-shadow: 0 6px 16px rgba(14,147,132,.25);}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 22px;}
div[data-testid="stForm"] {border-radius: 22px; border: 1px solid #EDF1F5;}
div[data-testid="stExpander"] details {border-radius: 18px; border: 1px solid #EDF1F5;}
div[data-testid="stDataFrame"] {border-radius: 16px; overflow: hidden; border: 1px solid #EDF1F5;}
div[data-testid="stPlotlyChart"] {border: 1px solid #EDF1F5; border-radius: 22px; padding: .6rem .4rem .2rem .4rem;}
div[data-testid="stMetric"] {background: #F8FAFC; border-radius: 18px; padding: .8rem 1rem;}
.fs-step {display: inline-grid; place-items: center; width: 2rem; height: 2rem; border-radius: 50%; background: #FFC24B;
        color: #14213D; font-weight: 800; margin-right: .6rem; font-size: 1rem;}
.fs-muted {color: #64748B; font-size: .92rem;}
.fs-feature {border-radius: 20px; padding: 1.1rem; height: 100%;}
.fs-feature b {display: block; margin: .5rem 0 .2rem 0; color: #14213D;}
.fs-feature span {font-size: .88rem; color: #475569;}
</style>
"""

# simple, original illustrations (inline SVG) for the hero banners
ILLUSTRATION = """<svg width="230" height="140" viewBox="0 0 230 140" xmlns="http://www.w3.org/2000/svg">
<rect x="8" y="18" width="214" height="114" rx="20" fill="#fff"/>
<rect x="30" y="86" width="18" height="32" rx="6" fill="#BFEDE4"/><rect x="58" y="70" width="18" height="48" rx="6" fill="#C7DCFD"/>
<rect x="86" y="78" width="18" height="40" rx="6" fill="#DCD0FC"/><rect x="114" y="56" width="18" height="62" rx="6" fill="#0E9384"/>
<rect x="142" y="64" width="18" height="54" rx="6" fill="#BFEDE4"/><rect x="170" y="44" width="18" height="74" rx="6" fill="#FFC24B"/>
<path d="M30 70 L70 52 L104 60 L140 36 L180 26 L204 14" stroke="#14213D" stroke-width="3" fill="none" stroke-linecap="round" stroke-dasharray="6 6"/>
<circle cx="204" cy="14" r="9" fill="#FFC24B" stroke="#14213D" stroke-width="3"/></svg>"""


def esc(value) -> str:
    """Anything typed by a user (dataset, workspace, people names) is escaped before it goes into HTML."""
    return html.escape(str(value))


def apply_style():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(page: str, chip: str = ""):
    chip_html = f'<span class="chip">{esc(chip)}</span>' if chip else ""
    st.markdown(f'<div class="fs-title"><div><h1>{ICONS.get(page, "")} {page}</h1><p>{SUBTITLES.get(page, "")}</p></div>'
                f'{chip_html}</div>', unsafe_allow_html=True)


def hero(title: str, text: str):
    st.markdown(f'<div class="fs-hero"><div><h2>{esc(title)}</h2><p>{esc(text)}</p></div>{ILLUSTRATION}</div>',
                unsafe_allow_html=True)


def pill(text, tone: str = "neutral") -> str:
    bg, fg = PILL.get(tone, PILL["neutral"])
    return f'<span class="fs-pill" style="background:{bg};color:{fg}">{esc(text)}</span>'


def kpis(items: list):
    """Pastel stat tiles. items: dicts with icon, label, value, tone and optional note / note_tone ('up'|'down')."""
    cells = []
    for it in items:
        bg, ic, accent = TONES[it.get("tone", "mint")]
        note = it.get("note")
        note_html = ""
        if note:
            cls = {"up": "fs-up", "down": "fs-down"}.get(it.get("note_tone"), "")
            note_html = f'<div class="nt {cls}" style="color:{accent if not cls else ""}">{esc(note)}</div>'
        cells.append(f'<div class="fs-kpi" style="background:{bg}"><div class="ic" style="background:{ic}">{it["icon"]}</div>'
                     f'<div class="lb">{esc(it["label"])}</div><div class="vl" title="{esc(it["value"])}">{esc(it["value"])}</div>'
                     f'{note_html}</div>')
    st.markdown(f'<div class="fs-kpis">{"".join(cells)}</div>', unsafe_allow_html=True)


def row(icon: str, tone: str, title, sub="", right_html: str = "") -> str:
    """One list line: coloured icon, title + subtitle, right-hand pills/text. Title/sub are escaped here."""
    _, ic, _ = TONES[tone]
    return (f'<div class="fs-row"><div class="ico" style="background:{ic}">{icon}</div><div class="main">'
            f'<div class="t">{esc(title)}</div><div class="s">{esc(sub)}</div></div>{right_html}</div>')


def card(title: str, rows_html: str, extra: str = ""):
    st.markdown(f'<div class="fs-card"><h4>{esc(title)}</h4>{rows_html}{extra}</div>', unsafe_allow_html=True)


def avatar(name: str, i: int = 0) -> str:
    tone = list(TONES.values())[i % len(TONES)]
    initials = "".join(p[0] for p in str(name).split()[:2]).upper() or "?"
    return f'<div class="fs-avatar" style="background:{tone[1]};color:{tone[2]}">{esc(initials)}</div>'


def step(n: int, title: str):
    st.markdown(f'<h3><span class="fs-step">{n}</span>{esc(title)}</h3>', unsafe_allow_html=True)


def styled(fig: go.Figure, height: int = 380, title: str = "") -> go.Figure:
    """One consistent chart style: clean background, soft grid, app colours, rounded bars, legend on top."""
    fig.update_layout(template="plotly_white", colorway=PALETTE, height=height,
                      title={"text": f"<b>{title}</b>" if title else "", "x": 0.01, "y": 0.97, "font": {"size": 16, "color": NAVY}},
                      margin={"l": 10, "r": 10, "t": 75 if title else 35, "b": 10},
                      legend={"orientation": "h", "yanchor": "bottom", "y": 1.01, "x": 0},
                      font={"family": "Plus Jakarta Sans, sans-serif", "color": "#475569"}, hovermode="x unified",
                      plot_bgcolor="#fff", paper_bgcolor="#fff", bargap=0.35)
    fig.update_traces(selector={"type": "bar"}, marker_cornerradius=8)
    fig.update_xaxes(showgrid=False, linecolor="#E2E8F0")
    fig.update_yaxes(gridcolor="#F1F4F8", zeroline=False)
    return fig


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

    left, right = st.columns([1.35, 1], gap="large")
    with left:
        st.markdown('<div class="fs-hero">', unsafe_allow_html=True)
        st.title("📈 ForeSightTS")
        st.markdown("### Forecast your business time series, compare models honestly, and decide with your team.")
        st.markdown('<p class="fs-muted">Upload sales or demand data, let the app clean it, see how every model would '
                    'have done on your own history, and share the results with your team.</p></div>',
                    unsafe_allow_html=True)
        f = st.columns(3)
        for col, (icon, title, text, tone) in zip(f, [
                ("🏁", "Fair model race", "Baselines, statistics and ML on the same past windows.", "mint"),
                ("🔮", "Honest forecasts", "80/95% bands, a confidence label and what-if scenarios.", "lavender"),
                ("👥", "Built for teams", "Shared workspaces, roles and saved AI chats.", "peach")]):
            bg, ic, _ = TONES[tone]
            col.markdown(f'<div class="fs-feature" style="background:{bg}"><div class="fs-kpi" style="padding:0">'
                         f'<div class="ic" style="background:{ic};margin:0">{icon}</div></div><b>{title}</b>'
                         f'<span>{text}</span></div>', unsafe_allow_html=True)
        st.markdown(ILLUSTRATION, unsafe_allow_html=True)
    with right:
        st.write("")
        with st.container(border=True):
            st.markdown("#### Sign in")
            if S.get("login_error"):
                st.error(S.pop("login_error"))
            try:
                if "google_url" not in S:
                    S["google_url"] = auth.google_login_url()
                st.link_button("Continue with Google", S["google_url"], type="primary", width="stretch")
                st.markdown('<p class="fs-muted" style="text-align:center;margin:.6rem 0">or</p>', unsafe_allow_html=True)
                with st.form("magic", border=False):
                    email = st.text_input("Email", placeholder="you@company.com")
                    if st.form_submit_button("Email me a sign-in link", width="stretch"):
                        auth.send_magic_link(email)
                        st.success("Check your inbox and open the link in this browser.")
            except auth.AuthError as exc:
                st.error(str(exc))
            st.caption("No password needed. Your data stays in your workspace.")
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
    used = store.workspace_usage_bytes(ctx.ws.id)
    first = (ctx.user.name or ctx.user.email or "there").split()[0].split("@")[0]
    page_header("Datasets", chip=f"📁 {ctx.ws.name}")
    n_runs = len(store.list_runs(ctx.ws.id))
    hero(f"Welcome back, {first} 👋",
         "Upload a sales or demand file, prepare it once, and every teammate can run models and forecasts on it."
         if not items else f"{len(items)} file(s) in this workspace and {n_runs} model run(s) so far. "
                           "Pick up where the team left off.")
    kpis([{"icon": "📄", "label": "Uploaded files", "value": sum(d.kind == "raw" for d in items), "tone": "sky"},
          {"icon": "✨", "label": "Prepared versions", "value": sum(d.kind == "prepared" for d in items), "tone": "mint"},
          {"icon": "🏁", "label": "Model runs", "value": n_runs, "tone": "lavender"},
          {"icon": "💾", "label": "Storage used", "value": fmt_bytes(used), "tone": "peach",
           "note": f"{used / storage.MAX_WORKSPACE_BYTES:.0%} of {fmt_bytes(storage.MAX_WORKSPACE_BYTES)}"}])

    if ctx.can("editor"):
        st.markdown("#### ⬆️ Upload")
        files = st.file_uploader("Upload CSV or Parquet files", type=["csv", "tsv", "txt", "parquet"],
                                 accept_multiple_files=True, key=f"upl_{S.get('upl_n', 0)}")
        if files and st.button("Upload", type="primary"):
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
        st.info("You can view datasets. Uploading needs the editor role.")

    items = store.list_datasets(ctx.ws.id)
    if not items:
        st.info("Nothing here yet.")
        return
    who = people(ctx)
    lines = []
    for d in reversed(items):                              # newest first
        lease = store.get_lease(d.id) if d.kind == "raw" else None
        status = (pill(f"✏️ being edited by {lease['name']}", "watch") if lease else
                  pill(f"Prepared v{d.version}", "good") if d.kind == "prepared" else pill("Raw file", "info"))
        lines.append(row("✨" if d.kind == "prepared" else "📄", "mint" if d.kind == "prepared" else "sky", d.name,
                         f"{d.n_rows:,} rows · {fmt_bytes(d.size_bytes)} · by {who.get(str(d.created_by), '?')}",
                         f'{status}<div class="r">{d.created_at:%d %b, %H:%M}</div>'))
    card("Your files", "".join(lines))

    st.markdown("#### 🔍 Preview")
    chosen = st.selectbox("Preview / delete", items, format_func=lambda d: f"{d.name} ({d.kind})", key="ds_pick")
    st.dataframe(load_df(chosen.storage_path).head(20), hide_index=True)
    if ctx.can("editor"):
        st.warning("Deleting a file also deletes everything built from it (prepared versions and model runs).")
        if st.checkbox("I understand", key="del_ok") and st.button(f"Delete '{chosen.name}'"):
            storage.delete(store.delete_dataset(ctx.ws.id, chosen.id))
            st.rerun()


# ======================================================================================= Prepare
def page_prepare(ctx: Ctx):
    page_header("Prepare")
    if not ctx.can("editor"):
        st.info("Preparing data needs the editor role.")
        return
    raws = [d for d in store.list_datasets(ctx.ws.id) if d.kind == "raw"]
    if not raws:
        st.info("Upload a file first (Datasets page).")
        return
    chosen = st.multiselect("Files to use (the first one is the main table)", raws, default=raws[:1],
                            format_func=lambda d: d.name)
    if not chosen:
        return
    primary = chosen[0]

    # --- edit lease: one editor at a time per dataset
    if S.get("lease_ds") and S["lease_ds"] != str(primary.id):
        store.release_lease(S["lease_ds"], ctx.user.user_id)
        S.pop("lease_ds")
    lease = store.get_lease(primary.id)
    if lease and str(lease["user_id"]) == str(ctx.user.user_id):
        store.refresh_lease(primary.id, ctx.user.user_id)
    elif lease:
        st.warning(f"✏️ {lease['name']} is editing '{primary.name}' (until {lease['expires_at']:%H:%M}). "
                   "You can still read it in Datasets; try again when they finish.")
        return
    else:
        if st.button("Start editing"):
            if store.acquire_lease(primary.id, ctx.user.user_id):
                S["lease_ds"] = str(primary.id)
                st.rerun()
            st.warning("Someone just started editing this file. Try again soon.")
        st.info("Click **Start editing** to reserve this file (you keep it for 15 minutes of activity).")
        return
    S["lease_ds"] = str(primary.id)

    paths = tuple(str(storage.fetch(d.storage_path)) for d in chosen)
    names = tuple(d.name for d in chosen)

    # --- 1. join
    step(1, "Join tables")
    info = table_info(paths, names)
    tables = info["tables"]
    joins = []
    if len(tables) > 1:
        st.caption("Pre-filled with the best matches the app found. Change any dropdown; choose '—' to skip a row.")
        for i in range(len(tables) - 1):
            guess = info["suggestions"][i] if i < len(info["suggestions"]) else None
            c = st.columns([2, 2, 2, 2, 1])
            lt = c[0].selectbox("Left table", ["—"] + tables, key=f"lt{i}",
                                index=tables.index(guess[0]) + 1 if guess else 0)
            if lt == "—":
                continue
            lc = c[1].selectbox("Column", info["columns"][lt], key=f"lc{i}_{lt}",
                                index=info["columns"][lt].index(guess[1]) if guess and guess[0] == lt else 0)
            rt = c[2].selectbox("Right table", tables, key=f"rt{i}", index=tables.index(guess[2]) if guess else 0)
            rc = c[3].selectbox("Column ", info["columns"][rt], key=f"rc{i}_{rt}",
                                index=info["columns"][rt].index(guess[3]) if guess and guess[2] == rt else 0)
            how = c[4].selectbox("Type", ["left", "inner", "full"], key=f"how{i}")
            joins.append((lt, lc, rt, rc, how))
    df, sql, source, used_joins = run_join(paths, names, tuple(joins))
    if source == "auto":
        st.success("No choices were made, so the app joined the tables automatically.")
    if ctx.technical or source != "single":
        with st.expander("SQL used"):
            st.code(sql, language="sql")
    st.dataframe(df.head(10), hide_index=True)

    # --- 2. schema
    step(2, "Confirm the columns")
    guess = ingest.detect_schema(df)
    cols, tag = list(df.columns), hashlib.md5("|".join(df.columns).encode()).hexdigest()[:6]
    c = st.columns(4)
    date_col = c[0].selectbox("Date column", cols, index=cols.index(guess.date_col), key=f"date_{tag}")
    target = c[1].selectbox("Column to predict", cols, index=cols.index(guess.target_col), key=f"tgt_{tag}")
    others = [x for x in cols if x not in (date_col, target)]
    series = c[2].multiselect("Series (one forecast per combination)", others,
                              default=[x for x in guess.series_cols if x in others], key=f"ser_{tag}")
    freq_opts = list(dict.fromkeys([guess.freq] + FREQ_CHOICES))
    freq = c[3].selectbox("Frequency", freq_opts, key=f"freq_{tag}")
    agg = st.selectbox("If a series has several rows on the same date, combine them by", ["sum", "mean", "min", "max", "last"])
    schema = ingest.detect_schema(df, date_col, target, series, freq, agg)
    for issue in ingest.validate(df, schema):
        {"error": st.error, "warning": st.warning}.get(issue.severity, st.info)(issue.detail)

    # --- 3. fill missing
    step(3, "Fill missing values")
    strategy = st.selectbox("Strategy", ingest.FILL_STRATEGIES, help="'auto' picks per series: zero for mostly-zero "
                            "data, linear for short gaps, seasonal average for long gaps.")
    long, fs = ingest.fill_missing(df, schema, strategy)
    st.info(fs.text())
    top = long.groupby("unique_id")["y"].sum().abs().nlargest(3).index.tolist()
    st.plotly_chart(line_chart(long, top, "Largest series after filling"))

    # --- save
    if st.button("Save prepared dataset", type="primary"):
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
    fig = go.Figure(go.Bar(x=list(range(len(vals))), y=[v or 0 for v in vals], marker_color=PALETTE[0]))
    if band:
        fig.add_hline(y=band, line_dash="dash", line_color="#94A3B8")
        fig.add_hline(y=-band, line_dash="dash", line_color="#94A3B8")
    return styled(fig, 260, title).update_layout(hovermode="closest")


def page_diagnostics(ctx: Ctx):
    page_header("Diagnostics")
    ds = pick_dataset(ctx)
    if ds is None:
        return
    diag = diagnose(ds.storage_path, int(ds.schema_json["season_length"]))
    summ = diag["summary"]
    kpis([{"icon": "📊", "label": "Series", "value": summ["n_series_total"], "tone": "sky"},
          {"icon": "🔁", "label": "Strong seasonality", "value": summ["n_strong_seasonality"], "tone": "lavender"},
          {"icon": "📉", "label": "Non-stationary", "value": summ["n_non_stationary"], "tone": "mint"},
          {"icon": "⚠️", "label": "With outliers", "value": summ["n_with_outliers"], "tone": "peach"},
          {"icon": "0️⃣", "label": "Mostly zeros", "value": summ["n_intermittent"], "tone": "rose"}])
    if summ["n_series_diagnosed"] < summ["n_series_total"]:
        st.caption(f"Diagnosed the {summ['n_series_diagnosed']} largest series.")

    if not ctx.technical:
        hist = load_df(ds.storage_path)
        top = hist.groupby("unique_id")["y"].sum().abs().nlargest(3).index.tolist()
        weekly = (hist[hist["unique_id"].isin(top)].set_index("ds").groupby("unique_id")["y"]
                  .resample("W").sum().reset_index())             # weekly totals read more easily than daily noise
        st.plotly_chart(line_chart(weekly, top, "Your three largest series (weekly totals)"))
        n = max(summ["n_series_diagnosed"], 1)
        def share(k):
            return summ[k] / n
        facts = [("🔁", "lavender", "Repeating pattern", f"{summ['n_strong_seasonality']} of {n} series have clear seasonality",
                  "good" if share("n_strong_seasonality") >= .5 else "info", "Helps forecasting"),
                 ("📈", "mint", "Stable level", f"{n - summ['n_non_stationary']} of {n} series keep a steady level",
                  "good" if share("n_non_stationary") < .3 else "watch", "Stable" if share("n_non_stationary") < .3 else "Drifting"),
                 ("⚠️", "peach", "Unusual spikes", f"{summ['n_with_outliers']} of {n} series contain spikes or drops",
                  "watch" if share("n_with_outliers") > .3 else "good", "Check events" if share("n_with_outliers") > .3 else "Few"),
                 ("0️⃣", "rose", "Mostly zeros", f"{summ['n_intermittent']} of {n} series are mostly zeros",
                  "risk" if share("n_intermittent") > .3 else "good", "Hard to forecast" if share("n_intermittent") > .3 else "Fine")]
        card("In short", "".join(row(i, t, title, sub, pill(lbl, tone)) for i, t, title, sub, tone, lbl in facts))
        client = ai_client_or_notice()
        if client and st.button("Explain in plain language"):
            S[f"verdicts_{ds.id}"] = llm.narrate_diagnostics(summ, client)
        res = S.get(f"verdicts_{ds.id}")
        if res:
            colours = {"good": ("#ECFDF3", "#12B76A"), "watch": ("#FFFAEB", "#F79009"), "risk": ("#FEF3F2", "#F04438")}
            for c in res["cards"]:
                bg, line = colours[c["verdict"]]
                st.markdown(f'<div class="fs-verdict" style="background:{bg};border-color:{line}">'
                            f'<b>{esc(c["headline"])}</b> {pill(c["verdict"], c["verdict"])}<p>{esc(c["explanation"])}</p>'
                            f'<p><i>Next step: {esc(c.get("action", ""))}</i></p></div>', unsafe_allow_html=True)
            show_disclaimer()
        return

    uid = st.selectbox("Series", list(diag["series"]))
    d = diag["series"][uid]
    hist = load_df(ds.storage_path)
    st.plotly_chart(line_chart(hist, [uid]))
    ac = d["autocorr"]
    c1, c2 = st.columns(2)
    c1.plotly_chart(_bars(ac["acf"], ac["band"], "ACF (dashed = 95% band)"))
    c2.plotly_chart(_bars(ac["pacf"], ac["band"], "PACF"))
    st.write("**Stationarity**", d["stationarity"])
    st.write("**Seasonality**", d["seasonality"])
    st.write("**Trend**", d["trend"], "  **Outliers**", {k: v for k, v in d["outliers"].items() if k != "indices"})


# ======================================================================================= Models
def render_run(ctx: Ctx, run_id):
    """Leaderboard, accuracy-vs-cost chart, confidence and the optional AI recommendation of one saved run."""
    saved = store.get_run(run_id)
    run, lb = saved["run"], saved["leaderboard"]
    cfg = run.config
    conf = cfg.get("confidence", "?")
    snaive = lb.loc[lb["model"] == "SeasonalNaive", "mase"]
    lift = (1 - run.best_mase / snaive.iloc[0]) * 100 if len(snaive) and snaive.iloc[0] else None
    kpis([{"icon": "🏆", "label": "Best model", "value": run.best_model, "tone": "sun"},
          {"icon": "🎯", "label": "Error (MASE)", "value": f"{run.best_mase:.3f}", "tone": "mint",
           "note": f"{'↗' if lift and lift > 0 else '↘'} {lift:+.0f}% vs seasonal naive" if lift is not None else None,
           "note_tone": "up" if lift and lift > 0 else "down"},
          {"icon": {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(conf, "⚪"), "label": "Confidence", "value": conf,
           "tone": {"High": "mint", "Medium": "peach", "Low": "rose"}.get(conf, "sky")},
          {"icon": "🧪", "label": "Models compared", "value": len(lb), "tone": "lavender"}])
    with st.expander("Why this confidence?", expanded=True):
        for reason in cfg.get("reasons", []):
            st.write("• " + reason)
    if cfg.get("failures"):
        st.warning("Some models could not run: " + "; ".join(f"{k} ({v})" for k, v in cfg["failures"].items()))
    if cfg.get("dropped_series"):
        st.warning(f"{len(cfg['dropped_series'])} series were too short to test and were left out.")

    simple = ["rank", "model", "tier", "MASE", "DirAcc", "lift_vs_snaive", "beats_baseline"]
    full = simple + ["MAE", "RMSE", "MAPE", "fit_seconds", "peak_ram_mb", "size_kb", "n_params"]
    table = lb.rename(columns={"mase": "MASE", "dir_acc": "DirAcc", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE"})
    best = table["MASE"].min()
    lines = []
    for i, rec in enumerate(table.sort_values("MASE").itertuples(index=False)):
        rank_bg = ["#FFE7A3", "#E2E8F0", "#FFDDB0"][i] if i < 3 else "#F1F5F9"
        lift_v = getattr(rec, "lift_vs_snaive", None)
        lift_html = (f'<span class="{"fs-up" if lift_v > 0 else "fs-down"}">{"↗" if lift_v > 0 else "↘"} {lift_v:+.0f}%</span>'
                     if lift_v is not None and pd.notna(lift_v) else "")
        tags = (pill("chosen", "good") if rec.model == run.best_model else "") + \
               (pill("beats baselines", "brand") if bool(getattr(rec, "beats_baseline", False)) else "")
        bar = int(100 * best / rec.MASE) if rec.MASE else 0
        lines.append(
            f'<div class="fs-row"><div class="fs-rank" style="background:{rank_bg}">{i + 1}</div><div class="main">'
            f'<div class="t">{esc(rec.model)} {pill(rec.tier, "ai" if rec.tier == "ml" else "info" if rec.tier == "classical" else "neutral")} {tags}</div>'
            f'<div style="background:#F1F5F9;border-radius:6px;height:7px;margin-top:6px;max-width:420px">'
            f'<div style="width:{bar}%;height:7px;border-radius:6px;background:{TEAL if i == 0 else "#99D8CF"}"></div></div></div>'
            f'<div class="r"><b style="color:{NAVY};font-size:1rem">{rec.MASE:.3f}</b><br>MASE {lift_html}</div></div>')
    card("Leaderboard", "".join(lines))
    if ctx.technical:
        st.dataframe(table[[c for c in full if c in table.columns]], hide_index=True)
    st.caption(MASE_HELP + " DirAcc = how often the model gets the direction (up/down) right.")

    fig = go.Figure()
    for tier, g in table.groupby("tier"):
        fig.add_scatter(x=g["fit_seconds"], y=g["MASE"], mode="markers+text", text=g["model"], name=tier,
                        textposition="top center")
    styled(fig, 380, "Accuracy vs cost (bottom-left is best)").update_layout(
        xaxis_title="Fit time (seconds, log scale)", yaxis_title="Error (MASE, lower is better)", xaxis_type="log",
        hovermode="closest")
    fig.update_traces(marker={"size": 13, "line": {"width": 1, "color": "#fff"}})
    st.plotly_chart(fig)

    client = get_llm()
    if client and st.button("Write a recommendation", key=f"rec_{run_id}"):
        S[f"rec_{run_id}"] = llm.narrate_leaderboard(table, run.best_model, cfg.get("confidence", ""),
                                                     cfg.get("reasons", []), client)
    if S.get(f"rec_{run_id}"):
        st.write(S[f"rec_{run_id}"]["text"])
        show_disclaimer()


def page_models(ctx: Ctx):
    page_header("Models")
    ds = pick_dataset(ctx)
    if ds is None:
        return
    c = st.columns(2)
    horizon = c[0].number_input("Forecast horizon (steps)", 1, 365, 14)
    windows = c[1].slider("Backtest windows", 1, 6, 3,
                          help="More windows = a more trustworthy score, but slower. Each window re-trains every model.")
    chosen = []
    box = st.container(border=True)
    box.markdown('<p class="fs-muted">Simple baselines always run, so every model is compared with them. '
                 'Hover the ⓘ for what each model does.</p>', unsafe_allow_html=True)
    for tier, title in (("baseline", "Baselines"), ("classical", "Classical statistics"), ("ml", "Machine learning"),
                        ("deep", "Deep learning")):
        box.markdown(f"**{title}**")
        cols = box.columns(5)
        for i, (name, (t, available, desc)) in enumerate([x for x in models.CATALOG.items() if x[1][0] == tier]):
            default = name in models.DEFAULT_MODELS
            if cols[i % 5].checkbox(name + ("" if available else " (coming soon)"),
                                    value=default, disabled=tier == "baseline" or not available, help=desc,
                                    key=f"m_{name}") and available:
                chosen.append(name)

    if not ctx.can("editor"):
        st.info("Running models needs the editor role.")
    elif st.button("Run backtest", type="primary"):
        bar = st.progress(0.0, text="Starting...")
        out = pipeline.run_forecast_job(
            ctx.ws.id, ctx.user.user_id, ds.id, int(horizon), windows, chosen,
            progress=lambda done, total, name: bar.progress(done / total, text=f"{name} ({done}/{total})"))
        bar.empty()
        S["last_run"] = str(out["run_id"])
    shown = S.get("last_run")
    if not shown:                                          # nothing run in this session: show the latest saved run
        earlier = store.list_runs(ctx.ws.id, ds.id)
        shown = str(earlier[0].id) if earlier else None
    if shown:
        st.divider()
        st.subheader("Results")
        render_run(ctx, shown)


# ======================================================================================= Forecast
def page_forecast(ctx: Ctx):
    page_header("Forecast")
    runs = store.list_runs(ctx.ws.id)
    if not runs:
        st.info("Run a backtest first (Models page).")
        return
    names = {d.id: d.name for d in store.list_datasets(ctx.ws.id)}
    run = st.selectbox("Run", runs, format_func=lambda r: f"{r.created_at:%Y-%m-%d %H:%M} · {names.get(r.dataset_id, '?')} · "
                       f"{r.best_model} · {r.horizon} steps")
    saved = store.get_run(run.id)
    if not saved:
        st.warning("Could not load run results.")
        return
    fc, ds = saved["forecast"], store.get_dataset(run.dataset_id)
    if ds is None:
        st.warning("The dataset for this run is no longer available.")
        return
    hist = load_df(ds.storage_path)
    cfg = run.config or {}
    conf = cfg.get("confidence", "?")
    st.markdown(f'{pill("Confidence: " + conf, CONF_TONE.get(conf, "neutral"))} {pill("Model: " + run.best_model, "brand")}',
                unsafe_allow_html=True)
    st.write("")
    kpis([{"icon": "📊", "label": "Series", "value": fc["unique_id"].nunique(), "tone": "sky"},
          {"icon": "⏱️", "label": "Horizon", "value": f"{run.horizon} steps", "tone": "lavender"},
          {"icon": "🔮", "label": "Forecast total", "value": f"{fc['yhat'].sum():,.0f}", "tone": "mint"},
          {"icon": "📅", "label": "Forecast until", "value": f"{fc['ds'].max():%d %b %Y}", "tone": "peach"}])
    with st.expander("Why this confidence?"):
        for reason in cfg.get("reasons", []):
            st.write("• " + reason)

    fc = fc.drop(columns=["model"], errors="ignore")
    st.subheader("What-if scenario")
    c = st.columns(3)
    pct = c[0].slider("Change the forecast by (%)", -50, 50, 0)
    d0, d1 = fc["ds"].min().date(), fc["ds"].max().date()
    start = c[1].date_input("From", d0, min_value=d0, max_value=d1)
    end = c[2].date_input("To", d1, min_value=d0, max_value=d1)
    scen, summary = forecast.apply_scenario(fc, pct / 100, start, end)
    if pct:
        st.metric("Total in the changed window", f"{summary['scenario_total']:,.0f}",
                  f"{summary['delta']:+,.0f} ({summary['delta_pct']:+.1f}%)")
        st.caption("Simple arithmetic on the forecast: 'what would the numbers be if…'. It does not say how likely that is.")

    top = hist.groupby("unique_id")["y"].sum().abs().nlargest(20).index.tolist()
    shown = st.multiselect("Series to show", sorted(fc["unique_id"].unique()), default=top[:2])
    fig = go.Figure()
    for i, uid in enumerate(shown):
        colour = PALETTE[i % len(PALETTE)]
        h = hist[hist["unique_id"] == uid].tail(3 * run.horizon)
        f, s = fc[fc["unique_id"] == uid], scen[scen["unique_id"] == uid]
        fig.add_scatter(x=h["ds"], y=h["y"], mode="lines", name=f"{uid} actual", legendgroup=str(uid),
                        line={"color": colour, "width": 2})
        fig.add_scatter(x=list(s["ds"]) + list(s["ds"])[::-1], y=list(s["hi95"]) + list(s["lo95"])[::-1], fill="toself",
                        line={"width": 0}, fillcolor=colour, opacity=0.15, hoverinfo="skip", showlegend=False,
                        legendgroup=str(uid))
        fig.add_scatter(x=s["ds"], y=s["yhat"], mode="lines", line={"dash": "dash", "color": colour, "width": 2.5},
                        name=f"{uid} forecast", legendgroup=str(uid))
        if pct:
            fig.add_scatter(x=f["ds"], y=f["yhat"], mode="lines", line={"dash": "dot", "color": "gray"},
                            name=f"{uid} original", legendgroup=str(uid))
    if len(fc):
        fig.add_vline(x=fc["ds"].min(), line_dash="dot", line_color="#94A3B8")
    styled(fig, 460)
    st.plotly_chart(fig)
    st.caption("Shaded band = 95% prediction interval: about 95 out of 100 real values should fall inside it.")

    fill_text = ""
    if ds and ds.fill_summary:
        try:
            fs = ds.fill_summary
            if isinstance(fs, str):
                fs = json.loads(fs)
            if isinstance(fs, dict) and "strategy" in fs:
                fill_text = ingest.FillSummary(
                    strategy=fs.get("strategy", "auto"),
                    n_filled=int(fs.get("n_filled", 0)),
                    by_method=fs.get("by_method", {}),
                    rows_added=int(fs.get("rows_added", 0)),
                    n_series=int(fs.get("n_series", 0)),
                    misaligned_dropped=int(fs.get("misaligned_dropped", 0)),
                    regular=bool(fs.get("regular", True)),
                ).text()
            elif isinstance(fs, str):
                fill_text = fs
        except Exception:
            fill_text = ""

    html = ""
    try:
        html = report.html_report({
            "title": f"Forecast: {ds.name}",
            "dataset_name": ds.name,
            "history": hist,
            "forecast": scen,
            "leaderboard": saved["leaderboard"].rename(
                columns={"mase": "MASE", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE", "dir_acc": "DirAcc"}
            ),
            "best_model": run.best_model,
            "horizon": run.horizon,
            "confidence": cfg.get("confidence"),
            "reasons": cfg.get("reasons"),
            "scenario": summary if pct else None,
            "fill_text": fill_text,
            "join_sql": getattr(ds, "join_sql", None),
        })
    except Exception as exc:
        logging.warning("Report generation failed: %s", exc)

    c1, c2 = st.columns(2)
    c1.download_button("Download forecast (CSV)", report.forecast_csv(scen), "forecast.csv", "text/csv")
    if html:
        c2.download_button("Download report (HTML)", html, "forecast_report.html", "text/html")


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


def page_ask(ctx: Ctx):
    page_header("Ask AI")
    client = ai_client_or_notice()
    ds = pick_dataset(ctx, key="ask_ds")
    if ds is None or client is None:
        return
    threads = chat.list_threads(ctx.ws.id, ctx.user.user_id)
    c = st.columns([3, 1])
    labels = {t["id"]: f"{t['title']}" + ("" if t["mine"] else f"  (shared by {t['owner']})") for t in threads}
    tid = c[0].selectbox("Conversation", [t["id"] for t in threads], format_func=lambda i: labels[i]) if threads else None
    if c[1].button("New chat"):
        S["thread_new"] = str(chat.new_thread(ctx.ws.id, ctx.user.user_id).id)
        st.rerun()
    if S.get("thread_new") and S["thread_new"] in {str(t["id"]) for t in threads}:
        tid = next(t["id"] for t in threads if str(t["id"]) == S.pop("thread_new"))
    if tid is None:
        st.info("Start a new chat to ask about your data.")
        return
    mine = next(t for t in threads if t["id"] == tid)["mine"]
    if mine:
        shared = st.toggle("Share this chat with the workspace (read-only for others)",
                           value=next(t for t in threads if t["id"] == tid)["shared"], key=f"share_{tid}")
        if shared != next(t for t in threads if t["id"] == tid)["shared"]:
            chat.set_shared(tid, ctx.user.user_id, shared)

    for m in chat.messages(tid, ctx.user.user_id):
        with st.chat_message(m["role"]):
            st.write(m["content"])
            if m["role"] == "assistant":
                if m["tools_used"]:
                    with st.expander("Sources: tools used"):
                        for t in m["tools_used"]:
                            st.code(f"{t['tool']} {t['arguments']}", language="json")
                show_disclaimer()

    if not mine:
        st.caption("This chat was shared with you; only its owner can add messages.")
    elif question := st.chat_input("Ask about your data, models or forecast"):
        history = chat.context(tid, ctx.user.user_id)
        chat.append(tid, ctx.user.user_id, "user", question)
        with st.spinner("Thinking..."):
            res = llm.answer(question, _analysis_context(ds), history, client)
        chat.append(tid, ctx.user.user_id, "assistant", res["answer"], res["tools_used"])
        st.rerun()


# ======================================================================================= History
def page_history(ctx: Ctx):
    page_header("History")
    who, names = people(ctx), {d.id: f"{d.name} v{d.version}" for d in store.list_datasets(ctx.ws.id)}
    runs = store.list_runs(ctx.ws.id)
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        lines = [row("🏁", "lavender", f"{r.best_model} on {names.get(r.dataset_id, '(deleted)')}",
                     f"by {who.get(str(r.run_by), '?')} · {r.horizon} steps · {r.n_windows} windows",
                     f'{pill((r.config or {}).get("confidence", "?"), CONF_TONE.get((r.config or {}).get("confidence"), "neutral"))}'
                     f'<div class="r">MASE {r.best_mase:.3f}<br>{r.created_at:%d %b, %H:%M}</div>') for r in runs]
        card("Model runs", "".join(lines) or '<p class="fs-muted">No runs yet.</p>')
    with right:
        events = workspace.history(ctx.ws.id, ctx.user.user_id)
        lines = [row("🏁" if "backtest" in e["what"] else "✨" if "prepared" in e["what"] else "📄",
                     "lavender" if "backtest" in e["what"] else "mint" if "prepared" in e["what"] else "sky",
                     e["who"], e["what"], f'<div class="r">{e["at"]:%d %b, %H:%M}</div>') for e in events]
        card("Activity", "".join(lines) or '<p class="fs-muted">Nothing yet.</p>')


# ======================================================================================= Members
def page_members(ctx: Ctx):
    page_header("Members")
    is_owner = ctx.can("owner")
    for i, m in enumerate(workspace.members(ctx.ws.id, ctx.user.user_id)):
        c = st.columns([3, 2, 1], vertical_alignment="center")
        c[0].markdown(f'<div class="fs-row" style="border:none;padding:.3rem 0">{avatar(m["display_name"], i)}'
                      f'<div class="main"><div class="t">{esc(m["display_name"])}</div><div class="s">{esc(m["email"] or "")}'
                      f'</div></div></div>', unsafe_allow_html=True)
        if is_owner:
            role = c[1].selectbox("Role", list(workspace.ROLES), index=list(workspace.ROLES).index(m["role"]),
                                  key=f"role_{m['user_id']}", label_visibility="collapsed")
            if role != m["role"]:
                workspace.set_role(ctx.ws.id, ctx.user.user_id, m["user_id"], role)
                st.rerun()
            if c[2].button("Remove", key=f"rm_{m['user_id']}"):
                workspace.remove_member(ctx.ws.id, ctx.user.user_id, m["user_id"])
                st.rerun()
        else:
            c[1].markdown(pill(m["role"], "brand"), unsafe_allow_html=True)
    if not is_owner:
        if st.button("Leave this workspace"):
            workspace.remove_member(ctx.ws.id, ctx.user.user_id, ctx.user.user_id)
            S.pop("ws_id", None)
            st.rerun()
        return

    st.subheader("Invite")
    st.code(ctx.ws.code)
    c = st.columns(2)
    default = c[0].selectbox("New members start as", ["viewer", "editor"], index=["viewer", "editor"].index(ctx.ws.default_role))
    if default != ctx.ws.default_role:
        workspace.set_default_role(ctx.ws.id, ctx.user.user_id, default)
        st.rerun()
    if c[1].button("Replace the code (old one stops working)"):
        workspace.rotate_code(ctx.ws.id, ctx.user.user_id)
        st.rerun()

    st.subheader("Backup")
    st.caption("The free database has no automatic backups. Download an export now and then.")
    if st.button("Prepare export"):
        S["export"] = workspace.export(ctx.ws.id, ctx.user.user_id)
    if S.get("export"):
        st.download_button("Download workspace (.zip)", S["export"], f"{ctx.ws.name}.zip", "application/zip")

    st.subheader("Danger zone")
    typed = st.text_input(f"Type the workspace name ({ctx.ws.name}) to delete everything in it")
    if typed == ctx.ws.name and st.button("Delete workspace permanently"):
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
        st.markdown('<div class="fs-brand"><div class="logo">📈</div>ForeSightTS</div>', unsafe_allow_html=True)
        name = user.name or user.email or "You"
        st.markdown(f'<div class="fs-user">{avatar(name, 3)}<div><div class="name">{esc(name)}</div>'
                    f'<div class="ws">{esc(ws.name)} · {esc(role)}</div></div></div>', unsafe_allow_html=True)
        st.write("")
        page = st.radio("Go to", list(PAGES), label_visibility="collapsed", format_func=lambda p: f"{ICONS[p]}  {p}",
                        key="nav")
        st.divider()
        mode = st.radio("View", ["Business", "Technical"], horizontal=True, key="mode",
                        help="Business: plain-language results. Technical: plots, SQL and cost numbers.")
        st.markdown('<div class="fs-tip"><b>💡 Tip</b><span>Business view explains results in plain words. '
                    'Switch to Technical for ACF plots, SQL and cost numbers.</span></div>', unsafe_allow_html=True)
        st.write("")
        if st.button("Switch workspace"):
            S.pop("ws_id", None)
            st.rerun()
        if st.button("Sign out"):
            auth.sign_out(user)
            S.clear()
            st.rerun()
    try:
        PAGES[page](Ctx(user, ws, role, mode))
    except EXPECTED_ERRORS as exc:
        st.error(str(exc))


main()
