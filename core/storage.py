"""Dataset files: turning uploads into compact Parquet and keeping them in Supabase Storage.

Why files and not database rows? Time-series tables are big and are only ever read whole. Parquet (zstd)
is typically 5-10x smaller than the CSV, and Supabase Storage's free tier holds 1 GB against the
database's 500 MB.

"""
from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import requests

BUCKET = "datasets"
MAX_RAW_UPLOAD = 200 * 1024 * 1024
MAX_STORED_BYTES = 50 * 1024 * 1024
MAX_WORKSPACE_BYTES = 500 * 1024 * 1024
TIMEOUT = 120
_DELETE_BATCH = 100


class StorageError(Exception):
    """Storage refused or failed; the message is safe to show the user."""


@dataclass(frozen=True)
class StoredFile:
    content_hash: str     
    path: str             
    size_bytes: int
    n_rows: int


# ======================================================================================= helpers
def _base() -> str:
    url = os.environ.get("SUPABASE_URL", "").rstrip("/")
    if not url:
        raise StorageError("SUPABASE_URL is not set.")
    return url


def _headers(**extra) -> dict:
    key = os.environ.get("SUPABASE_SERVICE_KEY", "")
    if not key:
        raise StorageError("SUPABASE_SERVICE_KEY is not set.")
    return {"Authorization": f"Bearer {key}", "apikey": key, **extra}


def _object_url(path: str) -> str:
    return f"{_base()}/storage/v1/object/{BUCKET}/{path}"


def _cache_dir() -> Path:
    d = Path(os.environ.get("FSTS_CACHE_DIR", "/tmp/fsts_cache"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _cache_path(path: str) -> Path:
    return _cache_dir() / path.replace("/", "__")


def content_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def object_path(workspace_id, digest: str) -> str:
    """workspaces/<workspace>/<hash>.parquet  - one object per distinct content per workspace."""
    return f"workspaces/{workspace_id}/{digest}.parquet"


def check_quota(used_bytes: int, new_bytes: int) -> None:
    if new_bytes > MAX_STORED_BYTES:
        raise StorageError(f"After compression the file is {new_bytes / 1e6:.0f} MB; the limit is "
                           f"{MAX_STORED_BYTES // 2**20} MB. Upload fewer columns/rows or split it.")
    if used_bytes + new_bytes > MAX_WORKSPACE_BYTES:
        raise StorageError(f"This workspace would exceed its {MAX_WORKSPACE_BYTES // 2**20} MB budget. "
                           "Delete datasets you no longer need.")


def to_parquet(df: pd.DataFrame, path: Path) -> None:
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path, compression="zstd")


# ======================================================================================= upload
def _put(workspace_id, local_parquet: Path, n_rows: int, used_bytes: int) -> StoredFile:
    data = local_parquet.read_bytes()
    check_quota(used_bytes, len(data))
    digest = content_hash(data)
    path = object_path(workspace_id, digest)
    r = requests.post(_object_url(path), data=data, timeout=TIMEOUT,
                      headers=_headers(**{"Content-Type": "application/octet-stream", "x-upsert": "true"}))
    if r.status_code >= 300:
        raise StorageError(f"Upload failed ({r.status_code}): {r.text[:200]}")
    local_parquet.replace(_cache_path(path))             # keep our copy: the next read needs no download
    return StoredFile(digest, path, len(data), n_rows)


def upload_file(local_path, workspace_id, used_bytes: int = 0) -> StoredFile:
    """Convert an uploaded CSV/TSV/Parquet to zstd Parquet with DuckDB (streams, so a big CSV does not have
    to fit in memory) and store it."""
    src = Path(local_path)
    if src.stat().st_size > MAX_RAW_UPLOAD:
        raise StorageError(f"{src.name} is {src.stat().st_size / 1e6:.0f} MB; the limit is "
                           f"{MAX_RAW_UPLOAD // 2**20} MB.")
    suffix = src.suffix.lower()
    if suffix == ".parquet":
        reader = "read_parquet(?)"
    elif suffix in (".csv", ".tsv", ".txt"):
        reader = "read_csv_auto(?, sample_size=-1)"
    else:
        raise StorageError(f"Unsupported file type: {src.name} (use CSV or Parquet).")
    tmp = _cache_dir() / f"upload-{uuid.uuid4().hex}.parquet"
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"COPY (SELECT * FROM {reader}) TO '{tmp}' (FORMAT PARQUET, COMPRESSION ZSTD)", [str(src)])
        n_rows = con.execute("SELECT count(*) FROM read_parquet(?)", [str(tmp)]).fetchone()[0]
        return _put(workspace_id, tmp, n_rows, used_bytes)
    finally:
        con.close()
        tmp.unlink(missing_ok=True)


def upload_df(df: pd.DataFrame, workspace_id, used_bytes: int = 0) -> StoredFile:
    """Store a DataFrame (a prepared dataset) the same way."""
    tmp = _cache_dir() / f"upload-{uuid.uuid4().hex}.parquet"
    try:
        to_parquet(df, tmp)
        return _put(workspace_id, tmp, len(df), used_bytes)
    finally:
        tmp.unlink(missing_ok=True)


# ======================================================================================= read / delete
def fetch(path: str) -> Path:
    """Local path of a stored file, downloading it first if it is not cached. The download goes to a
    temporary name and is renamed when complete, so a half-finished download is never used."""
    local = _cache_path(path)
    if local.exists():
        return local
    r = requests.get(_object_url(path), headers=_headers(), timeout=TIMEOUT)
    if r.status_code >= 300:
        raise StorageError(f"Download failed ({r.status_code}): {r.text[:200]}")
    tmp = local.with_name(local.name + f".{uuid.uuid4().hex}.part")
    tmp.write_bytes(r.content)
    tmp.replace(local)
    return local


def read(path: str) -> pd.DataFrame:
    return pd.read_parquet(fetch(path))


def delete(paths: Iterable[str]) -> None:
    """Remove objects (and our cached copies). Missing objects are not an error."""
    paths = list(dict.fromkeys(paths))
    for i in range(0, len(paths), _DELETE_BATCH):
        batch = paths[i:i + _DELETE_BATCH]
        r = requests.delete(f"{_base()}/storage/v1/object/{BUCKET}", json={"prefixes": batch},
                            headers=_headers(), timeout=TIMEOUT)
        if r.status_code >= 300:
            raise StorageError(f"Delete failed ({r.status_code}): {r.text[:200]}")
    for p in paths:
        _cache_path(p).unlink(missing_ok=True)


def ensure_bucket() -> None:
    """Create the private `datasets` bucket if it does not exist yet (run once at start-up)."""
    r = requests.post(f"{_base()}/storage/v1/bucket", timeout=TIMEOUT, headers=_headers(),
                      json={"id": BUCKET, "name": BUCKET, "public": False})
    exists = r.status_code == 409 or "already exists" in r.text.lower()
    if r.status_code >= 300 and not exists:
        raise StorageError(f"Could not create bucket ({r.status_code}): {r.text[:200]}")
