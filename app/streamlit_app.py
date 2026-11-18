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
    fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 30, "b": 10}, title=title, legend={"orientation": "h"})
    return fig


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

    st.title("📈 ForeSightTS")
    st.write("Forecast your business time series, compare models honestly, and decide with your team.")
    if S.get("login_error"):
        st.error(S.pop("login_error"))
    try:
        if "google_url" not in S:                     
            S["google_url"] = auth.google_login_url()
        st.link_button("Continue with Google", S["google_url"], type="primary")
        with st.form("magic"):
            email = st.text_input("…or get a sign-in link by email")
            if st.form_submit_button("Email me a link"):
                auth.send_magic_link(email)
                st.success("Check your inbox and open the link in this browser.")
    except auth.AuthError as exc:
        st.error(str(exc))
    st.stop()


# ======================================================================================= workspace picker
def workspace_gate(user: auth.AuthUser) -> tuple:
    """Returns (workspace, role) of the selected workspace, or shows the picker."""
    mine = workspace.list_for_user(user.user_id)
    chosen = next(((w, r) for w, r in mine if str(w.id) == S.get("ws_id")), None)
    if chosen:
        return chosen
    st.title("Your workspaces")
    st.caption("A workspace is a shared space for datasets, models and chats. Invite teammates with its code.")
    for w, role in mine:
        c1, c2 = st.columns([4, 1])
        c1.write(f"**{w.name}** · {role}")
        if c2.button("Open", key=f"open_{w.id}"):
            S["ws_id"] = str(w.id)
            st.rerun()
    new, join = st.columns(2)
    with new.form("create"):
        name = st.text_input("Create a workspace")
        if st.form_submit_button("Create"):
            S["ws_id"] = str(workspace.create(user.user_id, name).id)
            st.rerun()
    with join.form("join"):
        code = st.text_input("Join with a code")
        if st.form_submit_button("Join"):
            S["ws_id"] = str(workspace.join(user.user_id, code).id)
            st.rerun()
    st.stop()


# ======================================================================================= Datasets
def page_datasets(ctx: Ctx):
    st.header("Datasets")
    used = store.workspace_usage_bytes(ctx.ws.id)
    st.progress(min(used / storage.MAX_WORKSPACE_BYTES, 1.0),
                text=f"Storage used: {fmt_bytes(used)} of {fmt_bytes(storage.MAX_WORKSPACE_BYTES)}")

    if ctx.can("editor"):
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
    rows = []
    for d in items:
        lease = store.get_lease(d.id) if d.kind == "raw" else None
        rows.append({"name": d.name, "kind": d.kind, "version": f"v{d.version}" if d.kind == "prepared" else "",
                     "rows": d.n_rows, "size": fmt_bytes(d.size_bytes), "by": who.get(str(d.created_by), "?"),
                     "when": d.created_at.strftime("%Y-%m-%d %H:%M"),
                     "status": f"✏️ being edited by {lease['name']}" if lease else ""})
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    chosen = st.selectbox("Preview / delete", items, format_func=lambda d: f"{d.name} ({d.kind})", key="ds_pick")
    st.dataframe(load_df(chosen.storage_path).head(20), hide_index=True)
    if ctx.can("editor"):
        st.warning("Deleting a file also deletes everything built from it (prepared versions and model runs).")
        if st.checkbox("I understand", key="del_ok") and st.button(f"Delete '{chosen.name}'"):
            storage.delete(store.delete_dataset(ctx.ws.id, chosen.id))
            st.rerun()


# ======================================================================================= Prepare
def page_prepare(ctx: Ctx):
    st.header("Prepare data")
    st.caption("Join tables → confirm the columns → fill missing values → save. Nothing is overwritten: "
               "each save is a new version.")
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
    st.subheader("1 · Join tables")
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
    st.subheader("2 · Confirm the columns")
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
    st.subheader("3 · Fill missing values")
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
    fig = go.Figure(go.Bar(x=list(range(len(vals))), y=[v or 0 for v in vals]))
    if band:
        fig.add_hline(y=band, line_dash="dash")
        fig.add_hline(y=-band, line_dash="dash")
    fig.update_layout(height=250, margin={"l": 10, "r": 10, "t": 30, "b": 10}, title=title)
    return fig


def page_diagnostics(ctx: Ctx):
    st.header("Data diagnostics")
    ds = pick_dataset(ctx)
    if ds is None:
        return
    diag = diagnose(ds.storage_path, int(ds.schema_json["season_length"]))
    summ = diag["summary"]
    c = st.columns(5)
    c[0].metric("Series", summ["n_series_total"])
    c[1].metric("Strong seasonality", summ["n_strong_seasonality"])
    c[2].metric("Non-stationary", summ["n_non_stationary"])
    c[3].metric("With outliers", summ["n_with_outliers"])
    c[4].metric("Mostly zeros", summ["n_intermittent"])
    if summ["n_series_diagnosed"] < summ["n_series_total"]:
        st.caption(f"Diagnosed the {summ['n_series_diagnosed']} largest series.")

    if not ctx.technical:
        client = ai_client_or_notice()
        if client and st.button("Explain in plain language"):
            S[f"verdicts_{ds.id}"] = llm.narrate_diagnostics(summ, client)
        res = S.get(f"verdicts_{ds.id}")
        if res:
            for card in res["cards"]:
                box = {"good": st.success, "watch": st.warning, "risk": st.error}[card["verdict"]]
                box(f"**{card['headline']}**  \n{card['explanation']}  \n*Next step: {card['action']}*")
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
    st.success(f"Best model: **{run.best_model}** (MASE {run.best_mase:.3f}) · confidence: **{cfg.get('confidence', '?')}**")
    for reason in cfg.get("reasons", []):
        st.write("• " + reason)
    if cfg.get("failures"):
        st.warning("Some models could not run: " + "; ".join(f"{k} ({v})" for k, v in cfg["failures"].items()))
    if cfg.get("dropped_series"):
        st.warning(f"{len(cfg['dropped_series'])} series were too short to test and were left out.")

    simple = ["rank", "model", "tier", "MASE", "DirAcc", "lift_vs_snaive", "beats_baseline"]
    full = simple + ["MAE", "RMSE", "MAPE", "fit_seconds", "peak_ram_mb", "size_kb", "n_params"]
    table = lb.rename(columns={"mase": "MASE", "dir_acc": "DirAcc", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE"})
    st.dataframe(table[[c for c in (full if ctx.technical else simple) if c in table.columns]], hide_index=True)
    st.caption(MASE_HELP + " DirAcc = how often the model gets the direction (up/down) right.")

    fig = go.Figure()
    for tier, g in table.groupby("tier"):
        fig.add_scatter(x=g["fit_seconds"], y=g["MASE"], mode="markers+text", text=g["model"], name=tier,
                        textposition="top center")
    fig.update_layout(height=360, xaxis_title="Fit time (seconds)", yaxis_title="Error (MASE, lower is better)",
                      xaxis_type="log", title="Accuracy vs cost")
    st.plotly_chart(fig)

    client = get_llm()
    if client and st.button("Write a recommendation", key=f"rec_{run_id}"):
        S[f"rec_{run_id}"] = llm.narrate_leaderboard(table, run.best_model, cfg.get("confidence", ""),
                                                     cfg.get("reasons", []), client)
    if S.get(f"rec_{run_id}"):
        st.write(S[f"rec_{run_id}"]["text"])
        show_disclaimer()


def page_models(ctx: Ctx):
    st.header("Models")
    ds = pick_dataset(ctx)
    if ds is None:
        return
    c = st.columns(2)
    horizon = c[0].number_input("Forecast horizon (steps)", 1, 365, 14)
    windows = c[1].slider("Backtest windows", 1, 6, 3,
                          help="More windows = a more trustworthy score, but slower. Each window re-trains every model.")
    st.write("**Models** (simple baselines always run, so every model is compared with them)")
    chosen = []
    for tier, title in (("baseline", "Baselines"), ("classical", "Classical statistics"), ("ml", "Machine learning"),
                        ("deep", "Deep learning")):
        st.caption(title)
        cols = st.columns(5)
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
    if S.get("last_run"):
        render_run(ctx, S["last_run"])


# ======================================================================================= Forecast
def page_forecast(ctx: Ctx):
    st.header("Forecast")
    runs = store.list_runs(ctx.ws.id)
    if not runs:
        st.info("Run a backtest first (Models page).")
        return
    names = {d.id: d.name for d in store.list_datasets(ctx.ws.id)}
    run = st.selectbox("Run", runs, format_func=lambda r: f"{r.created_at:%Y-%m-%d %H:%M} · {names.get(r.dataset_id, '?')} · "
                       f"{r.best_model} · {r.horizon} steps")
    saved = store.get_run(run.id)
    fc, ds = saved["forecast"], store.get_dataset(run.dataset_id)
    hist = load_df(ds.storage_path)
    cfg = run.config
    badge = {"High": "🟢", "Medium": "🟡", "Low": "🔴"}.get(cfg.get("confidence"), "⚪")
    st.write(f"{badge} **Confidence: {cfg.get('confidence', '?')}** · model: **{run.best_model}**")
    with st.expander("Why this confidence?"):
        for reason in cfg.get("reasons", []):
            st.write("• " + reason)

    fc = fc.drop(columns=["model"])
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
    for uid in shown:
        h = hist[hist["unique_id"] == uid].tail(3 * run.horizon)
        f, s = fc[fc["unique_id"] == uid], scen[scen["unique_id"] == uid]
        fig.add_scatter(x=h["ds"], y=h["y"], mode="lines", name=f"{uid} actual", legendgroup=str(uid))
        fig.add_scatter(x=list(s["ds"]) + list(s["ds"])[::-1], y=list(s["hi95"]) + list(s["lo95"])[::-1], fill="toself",
                        line={"width": 0}, opacity=0.2, hoverinfo="skip", showlegend=False, legendgroup=str(uid))
        fig.add_scatter(x=s["ds"], y=s["yhat"], mode="lines", line={"dash": "dash"}, name=f"{uid} forecast",
                        legendgroup=str(uid))
        if pct:
            fig.add_scatter(x=f["ds"], y=f["yhat"], mode="lines", line={"dash": "dot", "color": "gray"},
                            name=f"{uid} original", legendgroup=str(uid))
    fig.update_layout(height=450, legend={"orientation": "h"}, margin={"l": 10, "r": 10, "t": 10, "b": 10})
    st.plotly_chart(fig)
    st.caption("Shaded band = 95% prediction interval: about 95 out of 100 real values should fall inside it.")

    fill_text = ingest.FillSummary(**ds.fill_summary).text() if ds.fill_summary else ""
    html = report.html_report({
        "title": f"Forecast: {ds.name}", "dataset_name": ds.name, "history": hist, "forecast": scen,
        "leaderboard": saved["leaderboard"].rename(columns={"mase": "MASE", "mae": "MAE", "rmse": "RMSE", "mape": "MAPE",
                                                            "dir_acc": "DirAcc"}),
        "best_model": run.best_model, "horizon": run.horizon, "confidence": cfg.get("confidence"),
        "reasons": cfg.get("reasons"), "scenario": summary if pct else None, "fill_text": fill_text,
        "join_sql": ds.join_sql})
    c1, c2 = st.columns(2)
    c1.download_button("Download forecast (CSV)", report.forecast_csv(scen), "forecast.csv", "text/csv")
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
    st.header("Ask AI")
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
    st.header("History")
    who, names = people(ctx), {d.id: f"{d.name} v{d.version}" for d in store.list_datasets(ctx.ws.id)}
    st.subheader("Model runs")
    runs = store.list_runs(ctx.ws.id)
    st.dataframe(pd.DataFrame([{"when": r.created_at.strftime("%Y-%m-%d %H:%M"), "by": who.get(str(r.run_by), "?"),
                                "dataset": names.get(r.dataset_id, "(deleted)"), "horizon": r.horizon,
                                "windows": r.n_windows, "best model": r.best_model, "MASE": r.best_mase} for r in runs]),
                 hide_index=True)
    st.subheader("Activity")
    st.dataframe(pd.DataFrame([{**e, "at": e["at"].strftime("%Y-%m-%d %H:%M")} for e in
                               workspace.history(ctx.ws.id, ctx.user.user_id)]), hide_index=True)


# ======================================================================================= Members
def page_members(ctx: Ctx):
    st.header("Members")
    is_owner = ctx.can("owner")
    for m in workspace.members(ctx.ws.id, ctx.user.user_id):
        c = st.columns([3, 2, 1])
        c[0].write(f"**{m['display_name']}**  \n{m['email'] or ''}")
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
            c[1].write(m["role"])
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
    user = login_gate()
    startup()
    ws, role = workspace_gate(user)
    with st.sidebar:
        st.title("📈 ForeSightTS")
        st.caption(f"{user.name or user.email}")
        st.write(f"**{ws.name}** · {role}")
        page = st.radio("Go to", list(PAGES), label_visibility="collapsed")
        mode = st.radio("View", ["Business", "Technical"], horizontal=True,
                        help="Business: plain-language results. Technical: plots, SQL and cost numbers.")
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
