# ForeSightTS — Architecture

## 1. System architecture

```mermaid
flowchart LR
    U[Browser user] -->|HTTPS :7860| NG
    C[External client / curl] -->|HTTPS :7860 /api/*| NG

    subgraph HF["Hugging Face Space (Docker container)"]
        NG[nginx reverse proxy]
        NG -->|/ websocket| ST[Streamlit UI :8501<br/>app/streamlit_app.py]
        NG -->|/api/*| FA[FastAPI :8000<br/>app/api.py]

        subgraph CORE["core/ (pure Python, no UI)"]
            AUTH[auth]
            WS[workspace]
            ING[ingest]
            FEAT[features]
            DIAG[diagnostics]
            MOD[models]
            MET[metrics]
            BT[backtest]
            FC[forecast]
            LLM[llm]
            CHAT[chat]
            REP[report]
            STO[storage]
            DB[store]
        end

        ST --> CORE
        FA --> CORE
        DUCK[(DuckDB<br/>in-memory, per request)]
        CACHE[(/tmp Parquet cache<br/>keyed by SHA-256)]
        ING --> DUCK
        FEAT --> DUCK
        LLM -->|run_sql SELECT-only| DUCK
        STO --> CACHE
    end

    subgraph SB["Supabase (free tier)"]
        SAUTH[Auth<br/>Google + magic link]
        PG[(Postgres + RLS<br/>workspaces, runs, metrics,<br/>forecasts, chats, leases)]
        BUCKET[(Storage bucket<br/>datasets/*.parquet)]
    end

    AUTH --> SAUTH
    WS --> PG
    DB --> PG
    CHAT --> PG
    STO --> BUCKET

    subgraph LLMP["LLM providers"]
        GROQ[Groq<br/>gpt-oss-120b]
        GEM[Gemini 2.5 Flash<br/>fallback]
    end
    LLM --> GROQ
    LLM -.429 / 5xx.-> GEM
```

**Rules**
- `core/` never imports Streamlit or FastAPI. UI and API are thin shells.
- Heavy data (rows) → Parquet in Storage → loaded into DuckDB per request. Light data (metadata, metrics, forecasts, chats) → Postgres.
- Nothing important lives on the HF disk; it is cache only.

---

## 2. Data pipeline (one forecast run)

```mermaid
flowchart TD
    A[Upload 1..N files] --> B[storage.upload<br/>Parquet + SHA-256]
    B --> C[ingest.load_files<br/>DuckDB tables]
    C --> D{More than one table?}
    D -- yes --> E[ingest.suggest_join_keys]
    E --> F{User filled dropdowns?}
    F -- yes --> G[ingest.join_tables user joins]
    F -- no --> H{Confident suggestion?}
    H -- yes --> G2[ingest.join_tables suggested joins]
    H -- no --> ASK[Ask user]
    D -- no --> I
    G --> I[ingest.detect_schema]
    G2 --> I
    I --> J[User confirms schema]
    J --> K[ingest.validate]
    K --> L[ingest.fill_missing<br/>user strategy or auto]
    L --> M[store.save_dataset<br/>new version]
    M --> N[diagnostics.run]
    N --> O[llm.narrate_diagnostics<br/>verdicts + disclaimer]
    M --> P[features.build<br/>DuckDB window SQL]
    P --> Q[backtest.run<br/>rolling-origin CV]
    M --> Q
    Q --> R[metrics.leaderboard<br/>+ resource stats]
    R --> S[forecast.fit_predict<br/>best model, 80/95 intervals]
    S --> T[forecast.apply_scenario<br/>optional what-if]
    S --> V[forecast.confidence_label]
    S --> W[store.save_run]
    W --> X[report.html_report / forecast_csv]
```

---

## 3. Request sequence (editor runs a backtest)

```mermaid
sequenceDiagram
    actor E as Editor
    participant UI as Streamlit
    participant WS as workspace
    participant ST as store
    participant SG as storage
    participant BT as backtest
    participant PG as Postgres

    E->>UI: Click "Run models"
    UI->>WS: require_role(user, ws, "editor")
    WS->>PG: SELECT role FROM members
    PG-->>WS: editor
    UI->>SG: fetch(dataset path)
    SG-->>UI: local Parquet (cache hit or download)
    UI->>BT: run(df, schema, config)
    BT-->>UI: BacktestResult (leaderboard + costs)
    UI->>ST: save_run(result, user)
    ST->>PG: INSERT runs, metrics, forecasts
    UI-->>E: Leaderboard + forecast chart
```

---

## 4. Class diagram

```mermaid
classDiagram
    direction LR

    %% ---------- ingest ----------
    class Schema {
        +str date_col
        +str target_col
        +str freq
        +list series_cols
        +int season_length
        +str agg
    }
    class JoinSpec {
        +str left_table
        +str left_col
        +str right_table
        +str right_col
        +str how
    }
    class JoinSuggestion {
        +JoinSpec spec
        +float score
        +float overlap
    }
    class Issue {
        +str kind
        +str severity
        +str detail
        +int count
    }
    class FillSummary {
        +str strategy
        +int n_filled
        +dict by_method
        +int rows_added
    }
    class NeedsUserInput {
        <<exception>>
    }
    JoinSuggestion --> JoinSpec

    %% ---------- models ----------
    class BaseForecaster {
        <<abstract>>
        +str name
        +str tier
        +fit(df) BaseForecaster
        +predict(h, levels) DataFrame
    }
    class StatsForecastModel {
        -model
        +fit(df)
        +predict(h, levels)
    }
    class MLForecaster {
        -estimator
        -FeatureConfig cfg
        -residual_q
        +fit(df)
        +predict(h, levels)
    }
    class DeepForecaster {
        +available = False
    }
    class ResourceStats {
        +float fit_seconds
        +float predict_seconds
        +float peak_ram_mb
        +float size_kb
        +int n_params
    }
    class FeatureConfig {
        +list lags
        +list windows
        +str country
    }
    BaseForecaster <|-- StatsForecastModel
    BaseForecaster <|-- MLForecaster
    BaseForecaster <|-- DeepForecaster
    BaseForecaster --> ResourceStats : profiled into
    MLForecaster --> FeatureConfig

    %% ---------- evaluation / forecast ----------
    class BacktestResult {
        +DataFrame cv
        +DataFrame leaderboard
        +str best_model
    }
    class ForecastResult {
        +DataFrame frame
        +str model
        +str confidence
        +list reasons
    }
    BacktestResult --> BaseForecaster : evaluates
    ForecastResult --> BaseForecaster : produced by

    %% ---------- llm ----------
    class LLMClient {
        +str provider
        +str model
        +chat(messages, tools) dict
    }
    class Verdicts {
        +str seasonality
        +str stationarity
        +str outliers
        +str data_quality
        +str recommendation
        +str disclaimer
    }
    LLMClient --> Verdicts : produces

    %% ---------- auth ----------
    class AuthUser {
        +str user_id
        +str email
        +str name
        +str access_token
        +str refresh_token
        +int expires_at
        +is_expired() bool
    }
    class AuthError {
        <<exception>>
    }

    %% ---------- persistence (ORM) ----------
    class Profile {
        +uuid user_id
        +str display_name
    }
    class Workspace {
        +uuid id
        +str name
        +str code
        +str default_role
    }
    class Member {
        +uuid workspace_id
        +uuid user_id
        +str role
    }
    class Dataset {
        +uuid id
        +uuid workspace_id
        +uuid parent_id
        +int version
        +str hash
        +str params_hash
        +json schema
        +json fill_summary
        +str join_sql
    }
    class Run {
        +uuid id
        +uuid dataset_id
        +uuid run_by
        +int horizon
        +str best_model
    }
    class Metric {
        +uuid run_id
        +str model
        +float mase
        +float mae
        +float rmse
        +float mape
        +float dir_acc
        +float fit_seconds
        +float peak_ram_mb
    }
    class Forecast {
        +uuid run_id
        +str series
        +date ds
        +float yhat
        +float lo80
        +float hi80
        +float lo95
        +float hi95
    }
    class EditLease {
        +uuid dataset_id
        +uuid user_id
        +datetime expires_at
    }
    class ChatThread {
        +uuid id
        +uuid workspace_id
        +uuid owner
        +bool shared
        +str title
    }
    class ChatMessage {
        +uuid thread_id
        +str role
        +str content
        +json tools_used
    }

    Workspace "1" --> "*" Member
    Profile "1" --> "*" Member
    Workspace "1" --> "*" Dataset
    Dataset "1" --> "*" Dataset : versions
    Dataset "1" --> "0..1" EditLease
    Dataset "1" --> "*" Run
    Run "1" --> "*" Metric
    Run "1" --> "*" Forecast
    Workspace "1" --> "*" ChatThread
    ChatThread "1" --> "*" ChatMessage
```

---

## 5. Roles

| Action | viewer | editor | owner |
|---|:-:|:-:|:-:|
| View datasets, results, history, shared chats | ✓ | ✓ | ✓ |
| Ask the AI, download reports | ✓ | ✓ | ✓ |
| Upload / clean / delete datasets, run models | | ✓ | ✓ |
| Manage members & roles, export workspace | | | ✓ |

Enforced twice: `workspace.require_role()` in Python, and Postgres row-level security.
