---
title: ForeSightTS
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ForeSightTS — forecasting & decision workbench for business time series

Upload your sales (or any time-series) files, let the app join and clean them, see **how every model performs on
your own data**, and forecast with honest uncertainty. Teams work in shared workspaces with roles, and an AI
assistant explains the numbers in plain language.

> **The AI only explains numbers the code already computed. Decisions and their outcomes are yours.**
> Every AI output carries that disclaimer.

## What it does

| Step | What you get |
|---|---|
| **Upload** | CSV / Parquet, stored compressed (Parquet) in Supabase Storage |
| **Join** | Several files → one table. Dropdowns are pre-filled with the best matching columns; your choice wins, else the app decides, else it asks |
| **Clean** | The app proposes the date, target and series columns; you confirm. Missing values: pick a strategy or let `auto` choose per series |
| **Diagnose** | Trend, seasonality, stationarity, autocorrelation (ACF/PACF), outliers. Plain-language verdict cards, or the technical view |
| **Backtest** | 9+ models (naive baselines, ETS/Theta/ARIMA, Ridge/RandomForest/XGBoost/LightGBM) on identical rolling windows. MAE, RMSE, MAPE, MASE, directional accuracy, lift over seasonal-naive, **plus fit time, memory and model size** |
| **Forecast** | Best model refit on all data, 80/95% prediction bands, High/Medium/Low confidence with reasons, **what-if scenario** (+/- % in a date range), CSV and HTML report |
| **Ask AI** | Questions about your data answered with 4 read-only tools; the tools used are shown. Chats are saved per workspace, private unless you share them |
| **Teams** | Workspaces joined by code; roles *viewer / editor / owner*; one editor per dataset at a time (15-minute lease); every change creates a new dataset version |

Deep-learning models (MLP, N-BEATS, LSTM) are shown as *coming soon*.

## Architecture in one picture

```
Browser ──► nginx :7860 ─┬─► Streamlit :8501   (UI, app/streamlit_app.py)
                         └─► FastAPI   :8000   (REST, app/api.py)
                               both call  core/  (all the logic, no UI code)
                                  │
        DuckDB (in-memory SQL) ◄──┤──► Supabase: Postgres (metadata, runs, chats) · Storage (Parquet) · Auth (Google / email link)
                                  └──► Groq gpt-oss-120b  →  Gemini 2.5 Flash (fallback)
```

More detail: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (diagrams), [`docs/FILE_STRUCTURE.md`](docs/FILE_STRUCTURE.md),
and the full design with every function: [`foresightts-design-spec.md`](foresightts-design-spec.md).

## Run it locally

You need Python 3.12 and a Supabase project (free). Set that up first (next section), then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # fill it in; set APP_URL=http://localhost:8501
set -a; source .env; set +a   # load the variables into your shell
streamlit run app/streamlit_app.py            # the web app
uvicorn app.api:app --port 8000               # optional: the REST API
```

## Set up the free services (about 30 minutes, once)

### 1. Supabase (database, files, login)
1. [supabase.com](https://supabase.com) → **New project** (free plan). Save the database password.
2. **SQL Editor** → paste all of [`supabase/schema.sql`](supabase/schema.sql) → **Run**. (Safe to re-run.)
3. **Project Settings → API**: copy the *Project URL* (`SUPABASE_URL`), the *anon / publishable* key (`SUPABASE_ANON_KEY`)
   and the *service_role* key (`SUPABASE_SERVICE_KEY`; secret, server only).
4. **Connect → Session pooler**: copy the connection string, put your password in it (`DATABASE_URL`). Use the *pooler*
   string: the direct one needs IPv6, which many hosts lack.
5. The private Storage bucket `datasets` is created automatically on first start.

### 2. Google sign-in
1. [Google Cloud Console](https://console.cloud.google.com) → *APIs & Services → Credentials → Create credentials → OAuth client ID → Web application*.
2. *Authorized redirect URI*: `https://<your-project-ref>.supabase.co/auth/v1/callback`.
3. Supabase → **Authentication → Providers → Google**: paste the client ID and secret, enable.
4. Supabase → **Authentication → URL Configuration**: set *Site URL* to your app URL and add `<APP_URL>/**` under *Redirect URLs*.

Email sign-in links work too, but Supabase's built-in mail sender only reaches your own project team. For everyone else,
add a free SMTP provider (Brevo, Resend) under *Authentication → SMTP*. Google sign-in needs no email at all.

### 3. AI keys (free)
[console.groq.com](https://console.groq.com) → `GROQ_API_KEY`. [aistudio.google.com](https://aistudio.google.com) → `GEMINI_API_KEY`
(used when Groq is rate-limited). One of them is enough; the app works without either, just without the AI explanations.

## Deploy on Hugging Face Spaces (free)

1. [huggingface.co/new-space](https://huggingface.co/new-space) → **SDK: Docker** → create.
2. Push this repository to the Space (it reads the header at the top of this README).
3. Space **Settings → Variables and secrets**: add every line of [`.env.example`](.env.example) as a *secret*.
   Set `APP_URL` to the direct address `https://<user>-<space>.hf.space` (no trailing slash), and add that same
   address + `/**` to Supabase's Redirect URLs.
4. **Open the app at the direct `.hf.space` address, not inside the huggingface.co page.** Google refuses to sign in
   inside the page's frame.

### Keep it alive
Free Supabase projects **pause after 7 days without activity**, and free Spaces sleep after a couple of idle days.
[`.github/workflows/keepalive.yml`](.github/workflows/keepalive.yml) calls `/api/health` once a day (it runs a
database query and wakes the Space). On GitHub: *Settings → Secrets and variables → Actions → New secret* `APP_URL`.

### Back up
The free database has no automatic backups. Owners: **Members → Prepare export → Download** gives a zip of every dataset,
run, forecast and chat. Do it now and then.

## Free-tier limits to know

| Limit | Value | What the app does |
|---|---|---|
| Stored file size | 50 MB (Supabase Free, per file) | Uploads up to 200 MB are accepted and compressed; if the Parquet is still over 50 MB you get a clear message |
| Storage per workspace | 500 MB (of Supabase's 1 GB total) | Meter on the Datasets page |
| Database | 500 MB | Only metadata, metrics and forecasts of the best model are stored |
| Server | 2 CPU cores | At most 2 forecast jobs at once (the API answers 429 when busy) |
| Sign-in e-mail | Team-only without custom SMTP | Use Google, or add SMTP |

## Tests

```bash
python -m pytest                      # pure tests; database tests are skipped
createdb fsts_test                    # then, to run everything (this database is wiped!):
TEST_DATABASE_URL=postgresql://postgres:pw@127.0.0.1/fsts_test python -m pytest
```
195 tests cover the data pipeline, models, backtesting, the AI tool sandbox, roles and permissions, the API and every
page of the web app (driven headlessly). GitHub Actions runs them on each push ([`ci.yml`](.github/workflows/ci.yml)).

## Design decisions worth knowing

- **One timeline for every model.** Rolling-origin cross-validation with identical cutoffs; a model never sees data after its cutoff.
- **MASE as the headline metric**, not MAPE: it works with zeros and compares across series. 1.0 = as good as repeating last season.
- **Simple baselines always run**, so you can see whether a complex model actually earns its cost.
- **ML models use SQL window features** computed in DuckDB with `1 PRECEDING` windows (no leakage), forecast recursively.
- **The AI cannot change anything.** Its SQL tool runs on a locked, in-memory copy: DuckDB's parser must report exactly one
  `SELECT`; no file or network access; 50-row cap; 4 tool calls maximum.
- **Permissions are checked in Python** (`workspace.require_role`) because the server's database login bypasses Supabase's
  row-level security; RLS still protects the public REST API.
- **Login secret stays on the server** (PKCE with a server-held verifier), because Streamlit reloads the page after the
  Google redirect and would lose a browser-held secret.

## Not in this version

Deep-learning models, inventory/stock decisions, hierarchical reconciliation, an optimisation agent, and drift monitoring
with uploaded actuals are planned for v2.
