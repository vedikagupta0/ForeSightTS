# ForeSightTS — File Structure

```
foresightts/
│
├── app/                         ── Thin shells. No business logic lives here.
│   ├── streamlit_app.py         UI: login, workspace picker, 9 pages, Business/Technical toggle, role-gated buttons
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
│   │
│   │   # AI & output
│   ├── llm.py                   Groq→Gemini client, diagnostic verdicts (JSON), Q&A with 4 read-only tools, disclaimer
│   └── report.py                Forecast CSV, HTML report (Jinja2 + Plotly)
│
├── supabase/
│   └── schema.sql               Tables, unique constraints, row-level security policies (run once in Supabase)
│
├── deploy/
│   └── nginx.conf               Single public port 7860 → /api/* to FastAPI :8000, / to Streamlit :8501
│
├── tests/
│   ├── test_metrics.py          Hand-computed MASE, directional accuracy, leaderboard flags
│   ├── test_ingest.py           Schema detection, join suggestions, every fill strategy
│   ├── test_features.py         Lag/rolling SQL correctness, no leakage
│   ├── test_models.py           Every model fits/predicts, intervals ordered, profiling populated
│   ├── test_backtest.py         Baselines always present, identical cutoffs
│   ├── test_forecast.py         Scenario keeps lo ≤ yhat ≤ hi
│   └── test_workspace.py        Viewer write → PermissionError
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
├── Dockerfile                   python:3.11-slim + nginx; runs start.sh
├── start.sh                     Starts uvicorn :8000, streamlit :8501, nginx (foreground)
├── requirements.txt             Pinned dependencies
├── .env.example                 Supabase, Groq, Gemini keys + model IDs
└── README.md                    What it is, live demo, setup, architecture image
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
