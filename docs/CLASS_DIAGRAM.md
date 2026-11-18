# ForeSightTS Schema Class Diagram

This document contains the structural class diagram for the ForeSightTS database schema ([schema.sql](../supabase/schema.sql)).

![Class Diagram](class_diagram.png)

```mermaid
classDiagram
    direction TB

    class Profile {
        +UUID user_id PK
        +String display_name
        +String email
        +Timestamp created_at
    }

    class Workspace {
        +UUID id PK
        +String name
        +String code
        +String default_role
        +UUID created_by FK
        +Timestamp created_at
    }

    class Member {
        +UUID workspace_id PK, FK
        +UUID user_id PK, FK
        +String role
        +Timestamp joined_at
    }

    class Dataset {
        +UUID id PK
        +UUID workspace_id FK
        +String name
        +String kind
        +UUID parent_id FK
        +Integer version
        +JSONB source_ids
        +String params_hash
        +JSONB params
        +JSONB schema_json
        +JSONB fill_summary
        +String join_sql
        +String content_hash
        +String storage_path
        +BigInt size_bytes
        +BigInt n_rows
        +UUID created_by FK
        +Timestamp created_at
    }

    class EditLease {
        +UUID dataset_id PK, FK
        +UUID user_id FK
        +Timestamp expires_at
    }

    class Run {
        +UUID id PK
        +UUID workspace_id FK
        +UUID dataset_id FK
        +UUID run_by FK
        +Integer horizon
        +Integer n_windows
        +JSONB config
        +String best_model
        +Float best_mase
        +Timestamp created_at
    }

    class Metric {
        +UUID run_id PK, FK
        +String model PK
        +String tier
        +Integer rank
        +Float mae
        +Float rmse
        +Float mape
        +Float mase
        +Float dir_acc
        +Float lift_vs_snaive
        +Boolean beats_baseline
        +Float fit_seconds
        +Float predict_seconds
        +Float peak_ram_mb
        +Float size_kb
        +BigInt n_params
    }

    class Forecast {
        +UUID run_id PK, FK
        +String model
        +String unique_id PK
        +Timestamp ds PK
        +Float yhat
        +Float lo80
        +Float hi80
        +Float lo95
        +Float hi95
    }

    class ChatThread {
        +UUID id PK
        +UUID workspace_id FK
        +UUID owner_id FK
        +String title
        +Boolean shared
        +Timestamp created_at
        +Timestamp updated_at
    }

    class ChatMessage {
        +BigInt id PK
        +UUID thread_id FK
        +String role
        +String content
        +JSONB tools_used
        +Timestamp created_at
    }

    %% Relationships
    Profile "1" <-- "0..*" Workspace : "created_by"
    Workspace "1" *-- "1..*" Member : "has members"
    Profile "1" <-- "0..*" Member : "user"

    Workspace "1" *-- "0..*" Dataset : "contains"
    Profile "1" <-- "0..*" Dataset : "uploaded_by"
    Dataset "0..1" <-- "0..*" Dataset : "parent_id (derives from)"
    Dataset "1" *-- "0..1" EditLease : "active lock"
    Profile "1" <-- "0..1" EditLease : "held_by"

    Workspace "1" *-- "0..*" Run : "executes"
    Dataset "1" <-- "0..*" Run : "trained_on"
    Profile "1" <-- "0..*" Run : "run_by"
    Run "1" *-- "0..*" Metric : "evaluates (leaderboard)"
    Run "1" *-- "0..*" Forecast : "produces (winning predictions)"

    Workspace "1" *-- "0..*" ChatThread : "contains"
    Profile "1" <-- "0..*" ChatThread : "owner"
    ChatThread "1" *-- "0..*" ChatMessage : "has messages"
```

