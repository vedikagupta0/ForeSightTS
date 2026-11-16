# ForeSightTS — File Structure

```
foresightts/
│
├── app/                         ── Thin shells. No business logic lives here.
│   ├── streamlit_app.py         UI: login, workspace picker, 8 pages, Business/Technical toggle, role-gated buttons
│   └── api.py                   FastAPI: POST /api/forecast, GET /api/health (keep-alive)
│
├── core/                        ── All logic. Pure Python, importable, testable. Never imports Streamlit/FastAPI.
│   │
│   │   # Identity & collaboration
│   ├── auth.py                  Supabase Auth: Google login URL, magic link, verify session/JWT, current user
│   ├── workspace.py             Create/join by code, members, roles, require_role(), history, export zip
│   ├── chat.py                  Chat threads + messages (private by default, shareable), last-N context
│   │
│   │   # Persistence
│   ├── storage.py               Parquet upload/download to Supabase Storage, SHA-256 local cache, size caps (50 MB stored file)
│   ├── store.py                 SQLAlchemy ORM (10 tables), dataset versions, edit leases, save runs
│   │
│   │   # Data → features
│   ├── ingest.py                Load files into DuckDB, suggest/apply joins, detect schema, validate, fill missing
│   ├── features.py              DuckDB SQL: calendar + holiday flags, LAG(), rolling mean/std window features
│   ├── diagnostics.py           Per-series facts: ADF/KPSS, STL seasonality, ACF/PACF, outliers, trend
│   │
│   │   # Modelling & evaluation
│   ├── models.py                One interface for Baseline / Classical / ML / Deep(coming soon) + resource profiling
│   ├── metrics.py               MAE, RMSE, MAPE, MASE, Directional Accuracy, lift vs seasonal naive, leaderboard
│   ├── backtest.py              Rolling-origin CV with identical cutoffs for all models, pick best, cost frame
│   ├── forecast.py              Final fit + 80/95% intervals, what-if scenario, confidence label
│   ├── pipeline.py              One forecast job end to end (shared by the web app and the API)
│   │
│   │   # AI & output
│   ├── llm.py                   Groq→Gemini client, diagnostic verdicts (JSON), Q&A with 4 read-only tools, disclaimer
│   └── report.py                Forecast CSV, HTML report (Jinja2 + Plotly)
│
├── supabase/
│   └── schema.sql               Tables, unique constraints, row-level security policies (run once in Supabase)
│
├── deploy/
│   ├── start.sh                 Starts uvicorn :8000, streamlit :8501, nginx (foreground)
│   └── nginx.conf               Single public port 7860 → /api/* to FastAPI :8000, / to Streamlit :8501
│
├── tests/                       195 tests (database tests need TEST_DATABASE_URL, see README)
│   ├── conftest.py              Shared fixtures: sample data, throwaway Postgres, fake Supabase Storage, a seeded team
│   ├── test_metrics.py          Hand-computed MASE, directional accuracy, leaderboard flags
│   ├── test_ingest.py           Schema detection, join suggestions, every fill strategy
│   ├── test_features.py         Lag/rolling SQL correctness, no leakage
│   ├── test_diagnostics.py      Stationarity, seasonality, outliers, trend
│   ├── test_models.py           Every model fits/predicts, intervals ordered, profiling populated
│   ├── test_auth.py             Login flow, token verification (forged / expired / wrong algorithm)
│   ├── test_storage.py          Parquet upload, quota, cache, delete (fake bucket)
│   ├── test_store.py            Dataset versions, edit leases under concurrency, saved runs
│   ├── test_workspace.py        Roles, join codes, last-owner protection, export, delete
│   ├── test_chat.py             Private by default, shared = read-only, last-10 context
│   ├── test_backtest.py         Identical cutoffs, no leakage, broken model reported, short history
│   ├── test_forecast.py         Scenario arithmetic, confidence rules
│   ├── test_llm.py              Retry/fallback, 4-tool cap, SQL sandbox refusing 13 hostile statements
│   ├── test_report.py           HTML escaping, disclaimer present
│   ├── test_api.py              401/403/404/400/422/429 and a full run through the API
│   └── test_app.py              Every page of the web app, driven headlessly with different roles
│
├── data/sample/
│   ├── sales.csv                Store × item daily sales with gaps + Diwali spikes
│   ├── stores.csv               store_id → region, city (demo join)
│   └── events.csv               Promotions calendar
│
├── docs/
│   ├── ARCHITECTURE.md          System, pipeline, sequence and class diagrams (Mermaid)
│   └── FILE_STRUCTURE.md        This file
│
├── .github/workflows/
│   ├── ci.yml                   Runs all tests (with Postgres) on every push
│   └── keepalive.yml            Daily ping of /api/health so Supabase never pauses
│
├── Dockerfile                   python:3.12-slim + nginx; runs deploy/start.sh
├── requirements.txt             Pinned dependencies
├── .env.example                 Supabase, Groq, Gemini keys + model IDs
└── README.md                    What it is, setup of Supabase / Google / Hugging Face, limits, design decisions
```

## Dependency direction (who may import whom)

```
app/*  ──►  core/*
                │
   ingest ◄── features ◄── models ◄── backtest ◄── forecast
     ▲                       │            │
     │                    metrics ◄───────┘
 diagnostics
   llm ──► (reads results via tools; never mutates)
   store / storage / workspace / chat / auth  ── persistence, used by app/* only
```

Rule: arrows point one way. Modelling files (`ingest → forecast`) have **no database or network code**, so they run and test offline.
