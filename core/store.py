"""Database layer: the ORM tables and every read/write the rest of the app needs.

Only this file (plus workspace.py and chat.py, which build on it) talks to Postgres. Nothing here knows
about Streamlit, FastAPI or Supabase Auth; it is plain SQLAlchemy over a DATABASE_URL.

Environment: DATABASE_URL - the Supabase "Session pooler" connection string (works over IPv4).
"""
from __future__ import annotations

import math
import os
import uuid
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Iterator, Optional

import pandas as pd
from sqlalchemy import (BigInteger, Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, func,
                        insert, select, text)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

LEASE_MINUTES = 15


# ======================================================================================= ORM tables
# These mirror supabase/schema.sql. The SQL file is what creates the tables; the classes only describe
# them to Python (checked against the real database once, when this file was written).
class Base(DeclarativeBase):
    pass


def _uuid_pk() -> Mapped[uuid.UUID]:
    return mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)


def _fk(target: str, **kw):
    return mapped_column(UUID(as_uuid=True), ForeignKey(target), **kw)


class Profile(Base):
    __tablename__ = "profiles"
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True)
    display_name: Mapped[str] = mapped_column(Text)
    email: Mapped[Optional[str]] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Workspace(Base):
    __tablename__ = "workspaces"
    id: Mapped[uuid.UUID] = _uuid_pk()
    name: Mapped[str] = mapped_column(Text)
    code: Mapped[str] = mapped_column(Text, unique=True)
    default_role: Mapped[str] = mapped_column(Text, default="editor")
    created_by: Mapped[Optional[uuid.UUID]] = _fk("profiles.user_id", nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Member(Base):
    __tablename__ = "members"
    workspace_id: Mapped[uuid.UUID] = _fk("workspaces.id", primary_key=True)
    user_id: Mapped[uuid.UUID] = _fk("profiles.user_id", primary_key=True)
    role: Mapped[str] = mapped_column(Text)
    joined_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[uuid.UUID] = _uuid_pk()
    workspace_id: Mapped[uuid.UUID] = _fk("workspaces.id")
    name: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(Text)                      
    parent_id: Mapped[Optional[uuid.UUID]] = _fk("datasets.id", nullable=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    source_ids: Mapped[list] = mapped_column(JSONB, default=list)
    params_hash: Mapped[Optional[str]] = mapped_column(Text)
    params: Mapped[Optional[dict]] = mapped_column(JSONB)
    schema_json: Mapped[Optional[dict]] = mapped_column(JSONB)
    fill_summary: Mapped[Optional[dict]] = mapped_column(JSONB)
    join_sql: Mapped[Optional[str]] = mapped_column(Text)
    content_hash: Mapped[str] = mapped_column(Text)
    storage_path: Mapped[str] = mapped_column(Text)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    n_rows: Mapped[int] = mapped_column(BigInteger)
    created_by: Mapped[Optional[uuid.UUID]] = _fk("profiles.user_id", nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class EditLease(Base):
    __tablename__ = "edit_leases"
    dataset_id: Mapped[uuid.UUID] = _fk("datasets.id", primary_key=True)
    user_id: Mapped[uuid.UUID] = _fk("profiles.user_id")
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class Run(Base):
    __tablename__ = "runs"
    id: Mapped[uuid.UUID] = _uuid_pk()
    workspace_id: Mapped[uuid.UUID] = _fk("workspaces.id")
    dataset_id: Mapped[uuid.UUID] = _fk("datasets.id")
    run_by: Mapped[Optional[uuid.UUID]] = _fk("profiles.user_id", nullable=True)
    horizon: Mapped[int] = mapped_column(Integer)
    n_windows: Mapped[int] = mapped_column(Integer)
    config: Mapped[dict] = mapped_column(JSONB, default=dict)
    best_model: Mapped[Optional[str]] = mapped_column(Text)
    best_mase: Mapped[Optional[float]] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class MetricRow(Base):                      
    __tablename__ = "metrics"
    run_id: Mapped[uuid.UUID] = _fk("runs.id", primary_key=True)
    model: Mapped[str] = mapped_column(Text, primary_key=True)
    tier: Mapped[Optional[str]] = mapped_column(Text)
    rank: Mapped[Optional[int]] = mapped_column(Integer)
    mae: Mapped[Optional[float]] = mapped_column(Float)
    rmse: Mapped[Optional[float]] = mapped_column(Float)
    mape: Mapped[Optional[float]] = mapped_column(Float)
    mase: Mapped[Optional[float]] = mapped_column(Float)
    dir_acc: Mapped[Optional[float]] = mapped_column(Float)
    lift_vs_snaive: Mapped[Optional[float]] = mapped_column(Float)
    beats_baseline: Mapped[Optional[bool]] = mapped_column(Boolean)
    fit_seconds: Mapped[Optional[float]] = mapped_column(Float)
    predict_seconds: Mapped[Optional[float]] = mapped_column(Float)
    peak_ram_mb: Mapped[Optional[float]] = mapped_column(Float)
    size_kb: Mapped[Optional[float]] = mapped_column(Float)
    n_params: Mapped[Optional[int]] = mapped_column(BigInteger)


class ForecastRow(Base):
    __tablename__ = "forecasts"
    run_id: Mapped[uuid.UUID] = _fk("runs.id", primary_key=True)
    model: Mapped[str] = mapped_column(Text)
    unique_id: Mapped[str] = mapped_column(Text, primary_key=True)
    ds: Mapped[datetime] = mapped_column(DateTime, primary_key=True)
    yhat: Mapped[Optional[float]] = mapped_column(Float)
    lo80: Mapped[Optional[float]] = mapped_column(Float)
    hi80: Mapped[Optional[float]] = mapped_column(Float)
    lo95: Mapped[Optional[float]] = mapped_column(Float)
    hi95: Mapped[Optional[float]] = mapped_column(Float)


class ChatThread(Base):
    __tablename__ = "chat_threads"
    id: Mapped[uuid.UUID] = _uuid_pk()
    workspace_id: Mapped[uuid.UUID] = _fk("workspaces.id")
    owner_id: Mapped[uuid.UUID] = _fk("profiles.user_id")
    title: Mapped[str] = mapped_column(Text)
    shared: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    thread_id: Mapped[uuid.UUID] = _fk("chat_threads.id")
    role: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    tools_used: Mapped[list] = mapped_column(JSONB, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


# ======================================================================================= connection
_engine = None
_Session: Optional[sessionmaker] = None


def get_engine(url: Optional[str] = None):
    """Create the engine once. Accepts a plain `postgresql://` URL (what Supabase shows) and switches it to
    the psycopg 3 driver. `prepare_threshold=None` turns off prepared statements, which Supabase's
    transaction pooler does not support; pre-ping drops connections the pooler closed while idle."""
    global _engine, _Session
    if _engine is None:
        url = url or os.environ.get("DATABASE_URL", "")
        if not url:
            raise RuntimeError("DATABASE_URL is not set (use the Supabase Session pooler connection string).")
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                url = "postgresql+psycopg://" + url[len(prefix):]
        _engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5,
                                connect_args={"prepare_threshold": None})
        _Session = sessionmaker(_engine, expire_on_commit=False)    
    return _engine


@contextmanager
def session() -> Iterator[Session]:
    """One transaction: commits when the block ends normally, rolls back on any error."""
    get_engine()
    with _Session() as s:
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise


def as_uuid(value) -> uuid.UUID:
    """Ids arrive as str (from the login token or a URL) or as UUID (from the database). The database accepts
    both, but Python's `==` between a str and a UUID is always False, so compare after converting."""
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def clean(value: Any) -> Any:
    """NaN / inf / pandas NA / numpy scalars -> plain Python values the database accepts (NaN -> NULL)."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


# ======================================================================================= datasets
def save_dataset(ws_id, name: str, kind: str, content_hash: str, storage_path: str, size_bytes: int, n_rows: int,
                 created_by, parent_id=None, source_ids: Optional[list] = None, params_hash: Optional[str] = None,
                 params: Optional[dict] = None, schema_json: Optional[dict] = None,
                 fill_summary: Optional[dict] = None, join_sql: Optional[str] = None) -> tuple[Dataset, bool]:
    """Insert a dataset row, or return the identical one that already exists.

    Returns (dataset, created). 'Identical' means the same file in the workspace (raw) or the same
    source + settings (prepared); the two partial unique indexes enforce it, so two people clicking at the
    same moment still end up with one row. A new prepared version gets number = highest sibling + 1."""
    with session() as s:
        version = 1
        if kind == "prepared":
            top = s.scalar(select(func.max(Dataset.version)).where(Dataset.parent_id == parent_id))
            version = (top or 0) + 1
        values = dict(id=uuid.uuid4(), workspace_id=ws_id, name=name, kind=kind, parent_id=parent_id,
                      version=version, source_ids=[str(i) for i in (source_ids or [])], params_hash=params_hash,
                      params=params, schema_json=schema_json, fill_summary=fill_summary, join_sql=join_sql,
                      content_hash=content_hash, storage_path=storage_path, size_bytes=size_bytes, n_rows=n_rows,
                      created_by=created_by)
        new_id = s.scalar(pg_insert(Dataset).values(**values).on_conflict_do_nothing().returning(Dataset.id))
        if new_id is not None:
            return s.get(Dataset, new_id), True
        if kind == "raw":
            where = (Dataset.workspace_id == ws_id, Dataset.content_hash == content_hash, Dataset.kind == "raw")
        else:
            where = (Dataset.parent_id == parent_id, Dataset.params_hash == params_hash, Dataset.kind == "prepared")
        return s.scalars(select(Dataset).where(*where)).one(), False


def get_dataset(dataset_id) -> Optional[Dataset]:
    with session() as s:
        return s.get(Dataset, dataset_id)


def list_datasets(ws_id) -> list[Dataset]:
    with session() as s:
        return list(s.scalars(select(Dataset).where(Dataset.workspace_id == ws_id)
                              .order_by(Dataset.created_at)))


def delete_dataset(ws_id, dataset_id) -> list[str]:
    """Delete a dataset and everything built from it (prepared versions, runs, leases: the database cascades).

    Returns the storage paths that are no longer used by any remaining dataset, so the caller can remove
    those Parquet files from Supabase Storage. A file still used by another dataset is kept."""
    with session() as s:
        root = s.get(Dataset, dataset_id)
        if root is None or root.workspace_id != as_uuid(ws_id):
            raise LookupError("Dataset not found in this workspace.")
        doomed, frontier = {root.id: root.storage_path}, [root.id]
        while frontier:                                          
            rows = s.execute(select(Dataset.id, Dataset.storage_path)
                             .where(Dataset.parent_id.in_(frontier))).all()
            frontier = [r.id for r in rows if r.id not in doomed]
            doomed.update({r.id: r.storage_path for r in rows})
        s.execute(text("DELETE FROM datasets WHERE id = :id"), {"id": dataset_id})
        still_used = set(s.scalars(select(Dataset.storage_path).where(Dataset.workspace_id == ws_id)))
        return sorted({p for p in doomed.values() if p not in still_used})


def workspace_usage_bytes(ws_id) -> int:
    """Stored bytes in a workspace. A Parquet file shared by several dataset rows is counted once."""
    with session() as s:
        sizes = s.execute(select(Dataset.storage_path, func.max(Dataset.size_bytes))
                          .where(Dataset.workspace_id == ws_id).group_by(Dataset.storage_path)).all()
        return int(sum(size for _, size in sizes))


# ======================================================================================= edit lease
# Reading a dataset is always allowed. Editing it (cleaning, filling, re-joining) needs the lease, so two
# people cannot overwrite each other's work. It expires on its own, so a closed tab never blocks anyone.
def acquire_lease(dataset_id, user_id, minutes: int = LEASE_MINUTES) -> bool:
    """Try to become the editor. One atomic statement: it inserts the lease, or takes over an existing one
    only if it is already ours or has expired. Time comes from the database clock, not from the app."""
    with session() as s:
        got = s.execute(text("""
            INSERT INTO edit_leases (dataset_id, user_id, expires_at)
            VALUES (:d, :u, now() + make_interval(mins => :m))
            ON CONFLICT (dataset_id) DO UPDATE
               SET user_id = EXCLUDED.user_id, expires_at = EXCLUDED.expires_at
             WHERE edit_leases.user_id = EXCLUDED.user_id OR edit_leases.expires_at < now()
            RETURNING user_id"""), {"d": dataset_id, "u": user_id, "m": minutes}).first()
        return got is not None


def refresh_lease(dataset_id, user_id, minutes: int = LEASE_MINUTES) -> bool:
    """Extend our own lease while we keep working. False if we no longer hold it."""
    with session() as s:
        got = s.execute(text("""
            UPDATE edit_leases SET expires_at = now() + make_interval(mins => :m)
             WHERE dataset_id = :d AND user_id = :u AND expires_at > now() RETURNING 1"""),
                        {"d": dataset_id, "u": user_id, "m": minutes}).first()
        return got is not None


def release_lease(dataset_id, user_id) -> None:
    with session() as s:
        s.execute(text("DELETE FROM edit_leases WHERE dataset_id = :d AND user_id = :u"),
                  {"d": dataset_id, "u": user_id})


def get_lease(dataset_id) -> Optional[dict]:
    """Who is editing right now? {'user_id', 'name', 'expires_at'} or None (no lease, or it expired)."""
    with session() as s:
        row = s.execute(text("""
            SELECT l.user_id, p.display_name AS name, l.expires_at
              FROM edit_leases l JOIN profiles p ON p.user_id = l.user_id
             WHERE l.dataset_id = :d AND l.expires_at > now()"""), {"d": dataset_id}).mappings().first()
        return dict(row) if row else None


# ======================================================================================= runs
_METRIC_COLUMNS = {"model": "model", "tier": "tier", "rank": "rank", "MAE": "mae", "RMSE": "rmse", "MAPE": "mape",
                   "MASE": "mase", "DirAcc": "dir_acc", "lift_vs_snaive": "lift_vs_snaive",
                   "beats_baseline": "beats_baseline", "fit_seconds": "fit_seconds",
                   "predict_seconds": "predict_seconds", "peak_ram_mb": "peak_ram_mb", "size_kb": "size_kb",
                   "n_params": "n_params"}
_FORECAST_COLUMNS = ["unique_id", "ds", "yhat", "lo80", "hi80", "lo95", "hi95"]


def save_run(ws_id, dataset_id, run_by, horizon: int, n_windows: int, config: dict, leaderboard: pd.DataFrame,
             best_model: str, forecast: Optional[pd.DataFrame] = None) -> uuid.UUID:
    """Store one backtest: the run row, one metrics row per model (the leaderboard), and the forecast of the
    best model. `leaderboard` uses the column names produced by metrics.leaderboard (MAE, MASE, DirAcc ...)
    plus optional tier / resource columns; columns that are missing are stored as NULL."""
    lb = leaderboard.rename(columns=_METRIC_COLUMNS)
    best_mase = lb.loc[lb["model"] == best_model, "mase"]
    run_id = uuid.uuid4()
    with session() as s:
        s.add(Run(id=run_id, workspace_id=ws_id, dataset_id=dataset_id, run_by=run_by, horizon=horizon,
                  n_windows=n_windows, config=config, best_model=best_model,
                  best_mase=clean(best_mase.iloc[0]) if len(best_mase) else None))
        s.flush()                                              
        wanted = [c for c in _METRIC_COLUMNS.values() if c in lb.columns]
        rows = [{**{k: clean(v) for k, v in rec.items()}, "run_id": run_id}
                for rec in lb[wanted].to_dict("records")]
        if rows:
            s.execute(insert(MetricRow), rows)
        if forecast is not None and len(forecast):
            cols = [c for c in _FORECAST_COLUMNS if c in forecast.columns]
            frows = [{**{k: clean(v) for k, v in rec.items()}, "run_id": run_id, "model": best_model}
                     for rec in forecast[cols].to_dict("records")]
            s.execute(insert(ForecastRow), frows)
    return run_id


def get_run(run_id) -> Optional[dict]:
    """A saved run as {'run': Run, 'leaderboard': DataFrame, 'forecast': DataFrame}, or None."""
    with session() as s:
        run = s.get(Run, run_id)
        if run is None:
            return None
        lb = pd.read_sql(select(MetricRow).where(MetricRow.run_id == run_id).order_by(MetricRow.rank), s.connection())
        fc = pd.read_sql(select(ForecastRow).where(ForecastRow.run_id == run_id)
                         .order_by(ForecastRow.unique_id, ForecastRow.ds), s.connection())
        return {"run": run, "leaderboard": lb.drop(columns="run_id"), "forecast": fc.drop(columns="run_id")}


def list_runs(ws_id, dataset_id=None) -> list[Run]:
    """Newest first, optionally only the runs of one dataset."""
    with session() as s:
        q = select(Run).where(Run.workspace_id == ws_id).order_by(Run.created_at.desc())
        if dataset_id is not None:
            q = q.where(Run.dataset_id == dataset_id)
        return list(s.scalars(q))
