"""core/ingest.py — raw files -> one clean, regular time-series table.

Flow
----
1. load_files()          each CSV/Parquet becomes a table in an in-memory DuckDB
2. suggest_join_keys()   score possible join columns between tables
3. join_tables()         user's dropdown joins win; else the best suggestions; else ask the user
4. detect_schema()       propose date / target / series columns / frequency (user confirms)
5. validate()            report problems (gaps, duplicates, nulls, ...)
6. fill_missing()        reindex every series to a regular grid and fill gaps by a chosen strategy

No Streamlit / network / database code in here, so everything is testable offline.
"""
from __future__ import annotations

import re
import warnings
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

import duckdb
import numpy as np
import pandas as pd

ALLOWED_HOW = ("left", "inner", "full", "right")           
FILL_STRATEGIES = ("auto", "ffill", "bfill", "linear", "seasonal_mean", "zero", "drop")
AUTO_ZERO_SHARE = 0.30        
AUTO_MAX_LINEAR_GAP = 3        


# =========================================================================== data classes
class NeedsUserInput(Exception):
    """Raised when we cannot decide safely and the user must choose (e.g. no confident join)."""

    def __init__(self, message: str, tables: Sequence[str] = ()):
        super().__init__(message)
        self.tables = list(tables)


@dataclass
class JoinSpec:
    left_table: str
    left_col: str
    right_table: str
    right_col: str
    how: str = "left"


@dataclass
class JoinSuggestion:
    spec: JoinSpec
    score: float
    name_score: float
    overlap: float


@dataclass
class JoinResult:
    df: pd.DataFrame
    sql: str
    joins: list
    source: str         


@dataclass
class Schema:
    date_col: str
    target_col: str
    series_cols: list = field(default_factory=list)
    freq: str = "D"
    season_length: int = 7
    agg: str = "sum"      


@dataclass
class Issue:
    kind: str
    severity: str        
    detail: str
    count: int = 0


@dataclass
class FillSummary:
    strategy: str
    n_filled: int = 0
    by_method: dict = field(default_factory=dict)
    rows_added: int = 0          
    n_series: int = 0
    misaligned_dropped: int = 0   
    regular: bool = True         

    def text(self) -> str:
        if self.n_filled == 0 and self.misaligned_dropped == 0:
            return "No gaps found - nothing was filled."
        parts = ", ".join(f"{v} by {k}" for k, v in sorted(self.by_method.items()))
        msg = f"{self.n_filled} missing values handled ({parts}); {self.rows_added} missing timestamps inserted."
        if self.misaligned_dropped:
            msg += f" {self.misaligned_dropped} rows were off the {self.strategy!r} frequency grid and dropped."
        if not self.regular:
            msg += " Rows were dropped, so the series now have gaps in time; models need regular data."
        return msg


# =========================================================================== helpers
def _q(ident: str) -> str:
    """Quote a SQL identifier."""
    return '"' + str(ident).replace('"', '""') + '"'


def _safe_name(stem: str, taken: set) -> str:
    name = re.sub(r"\W+", "_", stem).strip("_").lower() or "table"
    if name[0].isdigit():
        name = "t_" + name
    base, i = name, 2
    while name in taken:
        name, i = f"{base}_{i}", i + 1
    return name


def _category(dtype: str) -> str:
    d = dtype.upper()
    if d.startswith(("TIMESTAMP", "DATE")):
        return "date"
    if d in ("VARCHAR", "TEXT", "STRING") or d.startswith("ENUM"):
        return "str"
    if d in ("DOUBLE", "FLOAT", "REAL") or d.startswith("DECIMAL"):
        return "float"
    if d == "BOOLEAN":
        return "bool"
    if "INT" in d:
        return "int"
    return "other"


def _columns(con, table: str) -> list:
    return [(r[0], r[1]) for r in con.execute(f"DESCRIBE {_q(table)}").fetchall()]


def _tables(con) -> list:
    return [r[0] for r in con.execute("SHOW TABLES").fetchall()]


# =========================================================================== 1. load
def load_files(files) -> tuple:
    """Load CSV / Parquet files into a fresh in-memory DuckDB.

    files : {table_name: path} or a list of paths (table names come from file names).
    Returns (connection, [table names]).
    """
    if not isinstance(files, Mapping):
        files = {Path(p).stem: p for p in files}
    con = duckdb.connect(":memory:")
    taken: set = set()
    for raw_name, path in files.items():
        path = Path(path)
        name = _safe_name(raw_name, taken)
        taken.add(name)
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            con.execute(f"CREATE TABLE {_q(name)} AS SELECT * FROM read_parquet(?)", [str(path)])
        elif suffix in (".csv", ".tsv", ".txt"):
            con.execute(
                f"CREATE TABLE {_q(name)} AS SELECT * FROM read_csv_auto(?, sample_size=-1)", [str(path)]
            )
        else:
            raise ValueError(f"Unsupported file type: {path.name} (use CSV or Parquet)")
    return con, _tables(con)


# =========================================================================== 2. suggest joins
_GENERIC_TOKENS = {"id", "key", "code", "no", "num", "number"}


def _tokens(name: str) -> set:
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name)
    return {t for t in re.split(r"[^a-zA-Z0-9]+", name.lower()) if t}


def _name_score(a: str, b: str) -> float:
    if re.sub(r"\W", "", a.lower()) == re.sub(r"\W", "", b.lower()):
        return 1.0
    shared = (_tokens(a) & _tokens(b)) - _GENERIC_TOKENS
    return 0.6 if shared else 0.0


def suggest_join_keys(con, tables: Optional[Sequence[str]] = None, min_score: float = 0.5,
                      max_overlap_checks: int = 300) -> list:
    """Rank candidate join columns between every pair of tables.

    score = 0.4 * name similarity + 0.2 * same data type + 0.4 * value overlap
    A pair is only considered if at least one side is (almost) unique - i.e. it looks like a key.
    Integer columns with unrelated names are never suggested (their values overlap by chance).
    The unique side becomes the *right* table (the lookup/dimension table).
    """
    tables = list(tables or _tables(con))
    info = {}
    for t in tables:
        n = con.execute(f"SELECT COUNT(*) FROM {_q(t)}").fetchone()[0]
        cols = [(c, _category(ty)) for c, ty in _columns(con, t) if _category(ty) in ("int", "str", "date")]
        distinct = {}
        if cols and n:
            sel = ", ".join(f"COUNT(DISTINCT {_q(c)})" for c, _ in cols)
            row = con.execute(f"SELECT {sel} FROM {_q(t)}").fetchone()
            distinct = {c: row[i] for i, (c, _) in enumerate(cols)}
        info[t] = {"n": n, "cols": cols, "distinct": distinct}

    out, checks = [], 0
    for i, a in enumerate(tables):
        for b in tables[i + 1:]:
            for ca, cata in info[a]["cols"]:
                for cb, catb in info[b]["cols"]:
                    if cata != catb:
                        continue
                    ns = _name_score(ca, cb)
                    if ns == 0 and cata == "int":       
                        continue
                    da, db = info[a]["distinct"].get(ca, 0), info[b]["distinct"].get(cb, 0)
                    ua = da / info[a]["n"] >= 0.95 if info[a]["n"] else False
                    ub = db / info[b]["n"] >= 0.95 if info[b]["n"] else False
                    if not (ua or ub) or da == 0 or db == 0:
                        continue
                    if checks >= max_overlap_checks:
                        continue
                    checks += 1
                    inter = con.execute(
                        f"SELECT COUNT(*) FROM (SELECT DISTINCT CAST({_q(ca)} AS VARCHAR) v FROM {_q(a)} "
                        f"WHERE {_q(ca)} IS NOT NULL) x JOIN (SELECT DISTINCT CAST({_q(cb)} AS VARCHAR) v "
                        f"FROM {_q(b)} WHERE {_q(cb)} IS NOT NULL) y USING (v)"
                    ).fetchone()[0]
                    
                    denom = (db if ua and not ub else da if ub and not ua else min(da, db))
                    overlap = inter / denom if denom else 0.0
                    score = 0.4 * ns + 0.2 + 0.4 * overlap
                    if score < min_score:
                        continue
                    
                    if ua and not ub:
                        left, right = (b, cb), (a, ca)
                    elif ub and not ua:
                        left, right = (a, ca), (b, cb)
                    else:
                        left, right = ((a, ca), (b, cb)) if info[a]["n"] >= info[b]["n"] else ((b, cb), (a, ca))
                    out.append(JoinSuggestion(JoinSpec(left[0], left[1], right[0], right[1], "left"),
                                              round(score, 3), ns, round(overlap, 3)))
    out.sort(key=lambda s: -s.score)
    return out


# =========================================================================== 3. join
def _flip(how: str) -> str:
    return {"left": "right", "right": "left"}.get(how, how)


def _auto_joins(con, tables: Sequence[str], base: Optional[str], min_score: float) -> list:
    sugg = suggest_join_keys(con, tables, min_score)
    if base is None:
        base = max(tables, key=lambda t: con.execute(f"SELECT COUNT(*) FROM {_q(t)}").fetchone()[0])
    joined, remaining, chosen = {base}, set(tables) - {base}, []
    while remaining:
        step = None
        for s in sugg:                              
            l, r = s.spec.left_table, s.spec.right_table
            if l in joined and r in remaining:
                step = s.spec
                break
            if r in joined and l in remaining:          
                sp = s.spec
                step = JoinSpec(sp.right_table, sp.right_col, sp.left_table, sp.left_col, "left")
                break
        if step is None:
            raise NeedsUserInput(
                "Could not find a confident join for: " + ", ".join(sorted(remaining))
                + ". Please choose the join columns.", sorted(remaining))
        chosen.append(step)
        joined.add(step.right_table)
        remaining.discard(step.right_table)
    return chosen


def _validate_and_order(con, joins: Sequence[JoinSpec]) -> list:
    existing = set(_tables(con))
    cols = {t: {c for c, _ in _columns(con, t)} for t in existing}
    ordered, chain = [], []
    for j in joins:
        if j.how not in ALLOWED_HOW:
            raise ValueError(f"Unknown join type {j.how!r}; use one of {ALLOWED_HOW}")
        for t, c in ((j.left_table, j.left_col), (j.right_table, j.right_col)):
            if t not in existing:
                raise ValueError(f"Unknown table {t!r}")
            if c not in cols[t]:
                raise ValueError(f"Column {c!r} not found in table {t!r}")
        if not chain:
            chain = [j.left_table]
        if j.left_table in chain and j.right_table not in chain:
            ordered.append(j)
            chain.append(j.right_table)
        elif j.right_table in chain and j.left_table not in chain:
            ordered.append(JoinSpec(j.right_table, j.right_col, j.left_table, j.left_col, _flip(j.how)))
            chain.append(j.left_table)
        elif j.left_table in chain and j.right_table in chain:
            raise ValueError(f"Both {j.left_table!r} and {j.right_table!r} are already joined; "
                             "each join must bring in one new table.")
        else:
            raise ValueError(f"Join {j.left_table} -> {j.right_table} is not connected to the tables joined so far.")
    return ordered


def _build_join_sql(con, ordered: Sequence[JoinSpec]) -> str:
    base = ordered[0].left_table
    order = [base] + [j.right_table for j in ordered]
    cols = {t: [c for c, _ in _columns(con, t)] for t in order}

    
    drop_right: dict = {}
    coalesce: dict = {}
    for j in ordered:
        if j.left_col == j.right_col:
            drop_right[(j.right_table, j.right_col)] = (j.left_table, j.left_col)
            if j.how in ("full", "right"):
                coalesce[(j.left_table, j.left_col)] = (j.right_table, j.right_col)

    select, seen = [], set()
    for t in order:
        for c in cols[t]:
            if (t, c) in drop_right:
                continue
            expr = f"{_q(t)}.{_q(c)}"
            if (t, c) in coalesce:
                rt, rc = coalesce[(t, c)]
                expr = f"COALESCE({_q(t)}.{_q(c)}, {_q(rt)}.{_q(rc)})"
            alias = c if c not in seen else f"{t}__{c}"
            seen.add(alias)
            select.append(f"{expr} AS {_q(alias)}")
    sql = f"SELECT {', '.join(select)}\nFROM {_q(base)}"
    for j in ordered:
        sql += (f"\n{j.how.upper()} JOIN {_q(j.right_table)} "
                f"ON {_q(j.left_table)}.{_q(j.left_col)} = {_q(j.right_table)}.{_q(j.right_col)}")
    return sql


def join_tables(con, joins: Optional[Sequence[JoinSpec]] = None, tables: Optional[Sequence[str]] = None,
                base: Optional[str] = None, min_score: float = 0.5) -> JoinResult:
    """Join the loaded tables.

    Priority: 1) `joins` given by the user (dropdowns)  2) best automatic suggestions
              3) raise NeedsUserInput when no confident suggestion exists.
    """
    tables = list(tables or _tables(con))
    if len(tables) == 1:
        sql = f"SELECT * FROM {_q(tables[0])}"
        return JoinResult(con.execute(sql).df(), sql, [], "single")
    if joins:
        source, chosen = "user", list(joins)
    else:
        source, chosen = "auto", _auto_joins(con, tables, base, min_score)
    ordered = _validate_and_order(con, chosen)
    sql = _build_join_sql(con, ordered)
    return JoinResult(con.execute(sql).df(), sql, ordered, source)


# =========================================================================== 4. schema
_DATE_HINTS = ("date", "time", "day", "month", "week", "period", "ds", "timestamp")
_TARGET_HINTS = ("sales", "demand", "quantity", "qty", "units", "revenue", "amount", "volume", "orders",
                 "sold", "traffic", "count", "value", "target", "y")


def _is_id_like(name: str) -> bool:
    n = name.lower()
    return bool(_tokens(n) & {"id", "key", "code", "sku", "index", "idx", "uuid"}) or n.endswith("id")


def _parse_dates(s: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(s):
        out = s
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = pd.to_datetime(s, errors="coerce")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_localize(None)
    return out


def _detect_date_col(df: pd.DataFrame) -> str:
    best, best_key = None, None
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
            continue
        sample = s.dropna().head(2000)
        if sample.empty:
            continue
        rate = _parse_dates(sample).notna().mean()
        if rate < 0.9:
            continue
        hint = any(h in c.lower() for h in _DATE_HINTS)
        key = (round(rate, 2), hint, df[c].nunique())
        if best_key is None or key > best_key:
            best, best_key = c, key
    if best is None:
        raise ValueError("Could not find a date column. Please choose it manually.")
    return best


def _detect_target_col(df: pd.DataFrame, exclude: set) -> str:
    n = len(df)
    cands = []
    for c in df.columns:
        s = df[c]
        if c in exclude or pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
            continue
        if _is_id_like(c):
            continue
        if pd.api.types.is_integer_dtype(s) and n and s.nunique() / n > 0.9:   # looks like a row index
            continue
        low = c.lower()
        hint_rank = next((i for i, h in enumerate(_TARGET_HINTS) if h in _tokens(low) or low == h), 99)
        cands.append((hint_rank, -float(np.nanvar(s.to_numpy(float))) if s.notna().any() else 0.0, c))
    if not cands:
        raise ValueError("Could not find a numeric target column. Please choose it manually.")
    return min(cands)[2]


def _detect_series_cols(df: pd.DataFrame, date_col: str, target_col: str) -> list:
    dates = _parse_dates(df[date_col])
    n = len(df)
    cands = []
    for c in df.columns:
        if c in (date_col, target_col):
            continue
        s = df[c]
        k = s.nunique()
        stringy = (pd.api.types.is_object_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)
                   or pd.api.types.is_string_dtype(s))
        intid = pd.api.types.is_integer_dtype(s) and _is_id_like(c)
        if (stringy or intid) and 2 <= k <= min(1000, max(2, n // 2)):
            cands.append(c)

    def dups(cols):
        keys = pd.DataFrame({"__d": dates}).join(df[cols]) if cols else pd.DataFrame({"__d": dates})
        return int(keys.duplicated().sum())

    chosen, cur = [], dups([])
    while cur > 0 and cands:
        scored = sorted(((dups(chosen + [c]), not _is_id_like(c), df[c].nunique(), c) for c in cands))
        best_dups, _, _, best = scored[0]
        if best_dups >= cur:
            break
        chosen.append(best)
        cands.remove(best)
        cur = best_dups
    return chosen


def season_length_for(freq: str) -> int:
    m = re.match(r"^(\d*)([A-Za-z]+)", freq or "")
    if not m:
        return 1
    n, unit = m.group(1), m.group(2).upper()
    if n not in ("", "1"):
        return 1
    if unit == "D":
        return 7
    if unit == "B":
        return 5
    if unit == "H":
        return 24
    if unit.startswith("W"):
        return 52
    if unit.startswith("M"):
        return 12
    if unit.startswith("Q"):
        return 4
    return 1


def _detect_freq(dates: pd.Series, groups: Optional[pd.Series] = None) -> str:
    d = pd.DataFrame({"ds": dates, "g": groups if groups is not None else 0}).dropna()
    longest = d.groupby("g").size().idxmax()
    idx = pd.DatetimeIndex(sorted(d.loc[d["g"] == longest, "ds"].unique()))
    if len(idx) >= 3:
        try:
            f = pd.infer_freq(idx)
        except ValueError:
            f = None
        if f:
            return f

    gaps = d.sort_values(["g", "ds"]).groupby("g")["ds"].diff().dropna().dt.total_seconds() / 86400
    gap = float(gaps.median()) if len(gaps) else 1.0
    alld = pd.DatetimeIndex(d["ds"].unique())
    if gap < 0.9:
        return "h"
    if gap <= 1.5:
        return "D"
    if 6.5 <= gap <= 7.5:
        weekday = int(pd.Series(alld.dayofweek).mode()[0])
        return "W-" + ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"][weekday]
    if 27 <= gap <= 32:
        if (alld.day == 1).all():
            return "MS"
        if alld.is_month_end.all():
            return "ME"
    return f"{max(1, int(round(gap)))}D"


def detect_schema(df: pd.DataFrame, date_col: Optional[str] = None, target_col: Optional[str] = None,
                  series_cols: Optional[Sequence[str]] = None, freq: Optional[str] = None,
                  agg: str = "sum") -> Schema:
    """Propose a Schema. Anything the user already chose (non-None args) is kept as given."""
    date_col = date_col or _detect_date_col(df)
    target_col = target_col or _detect_target_col(df, {date_col})
    if series_cols is None:
        series_cols = _detect_series_cols(df, date_col, target_col)
    series_cols = list(series_cols)
    dates = _parse_dates(df[date_col])
    if freq is None:
        groups = df[series_cols].astype(str).agg("|".join, axis=1) if series_cols else None
        freq = _detect_freq(dates, groups)
    return Schema(date_col, target_col, series_cols, freq, season_length_for(freq), agg)


def to_long(df: pd.DataFrame, schema: Schema) -> pd.DataFrame:
    """Raw frame -> long frame [unique_id, ds, y]; duplicate (series, date) rows are aggregated."""
    d = pd.DataFrame({"ds": _parse_dates(df[schema.date_col]),
                      "y": pd.to_numeric(df[schema.target_col], errors="coerce")})
    if schema.series_cols:
        d["unique_id"] = df[schema.series_cols].astype(str).agg("|".join, axis=1).to_numpy()
    else:
        d["unique_id"] = "series"
    d = d.dropna(subset=["ds"])
    g = d.groupby(["unique_id", "ds"])["y"]
    out = (g.sum(min_count=1) if schema.agg == "sum" else getattr(g, schema.agg)()).reset_index()
    return out.sort_values(["unique_id", "ds"]).reset_index(drop=True)


# =========================================================================== 5. validate
def _grid(lo, hi, freq: str) -> pd.DatetimeIndex:
    return pd.date_range(lo, hi, freq=freq)


def validate(df: pd.DataFrame, schema: Schema) -> list:
    issues: list = []
    raw_dates = _parse_dates(df[schema.date_col])
    bad = int(raw_dates.isna().sum())
    if bad:
        issues.append(Issue("bad_dates", "error", f"{bad} rows have an unreadable date and will be ignored.", bad))

    tgt = pd.to_numeric(df[schema.target_col], errors="coerce")
    nulls = int(tgt.isna().sum())
    if nulls:
        issues.append(Issue("null_target", "warning", f"{nulls} rows have an empty target value.", nulls))
    neg = int((tgt < 0).sum())
    if neg:
        issues.append(Issue("negative_target", "warning", f"{neg} rows have a negative target value.", neg))

    keys = df[schema.series_cols].astype(str).agg("|".join, axis=1) if schema.series_cols else pd.Series("series", index=df.index)
    dup = int(pd.DataFrame({"k": keys, "d": raw_dates}).dropna().duplicated().sum())
    if dup:
        issues.append(Issue("duplicates", "warning",
                            f"{dup} duplicate (series, date) rows; they will be combined with '{schema.agg}'.", dup))

    long = to_long(df, schema)
    missing = misaligned = 0
    short = []
    min_len = max(2 * schema.season_length, 10)
    for uid, g in long.groupby("unique_id"):
        grid = _grid(g["ds"].min(), g["ds"].max(), schema.freq)
        on_grid = g["ds"].isin(grid)
        misaligned += int((~on_grid).sum())
        missing += int(len(grid) - on_grid.sum())
        if len(grid) < min_len:
            short.append(str(uid))
    if missing:
        issues.append(Issue("missing_timestamps", "warning",
                            f"{missing} timestamps are missing inside the series' date ranges.", missing))
    if misaligned:
        issues.append(Issue("misaligned", "error",
                            f"{misaligned} dates do not fit the detected frequency '{schema.freq}'.", misaligned))
    if short:
        shown = ", ".join(short[:5]) + ("..." if len(short) > 5 else "")
        issues.append(Issue("short_series", "warning",
                            f"{len(short)} series have fewer than {min_len} points ({shown}); "
                            "seasonal models may be unreliable.", len(short)))
    issues.append(Issue("summary", "info",
                        f"{long['unique_id'].nunique()} series, {len(long)} rows, "
                        f"{long['ds'].min():%Y-%m-%d} to {long['ds'].max():%Y-%m-%d}, frequency '{schema.freq}'.",
                        long["unique_id"].nunique()))
    return issues


# =========================================================================== 6. fill missing
def _seasonal_mean(v: np.ndarray, m: int) -> np.ndarray:
    m = max(1, int(m))
    pos = np.arange(len(v)) % m
    obs = ~np.isnan(v)
    if not obs.any():
        return np.zeros_like(v)
    sums = np.bincount(pos[obs], weights=v[obs], minlength=m)
    cnt = np.bincount(pos[obs], minlength=m)
    overall = float(np.nanmean(v))
    means = np.where(cnt > 0, sums / np.maximum(cnt, 1), overall)
    return np.where(obs, v, means[pos])


def _linear(v: np.ndarray) -> np.ndarray:
    return pd.Series(v).interpolate(method="linear", limit_direction="both").to_numpy()


def _fill_series(v: np.ndarray, strategy: str, m: int) -> tuple:
    """Fill NaNs in a regular series. Returns (filled values, label per position or '')."""
    mask = np.isnan(v)
    labels = np.array([""] * len(v), dtype=object)
    if not mask.any():
        return v, labels
    if mask.all():
        labels[mask] = "zero"
        return np.zeros_like(v), labels

    if strategy == "zero":
        out = np.where(mask, 0.0, v)
        labels[mask] = "zero"
    elif strategy == "linear":
        out = _linear(v)
        labels[mask] = "linear"
    elif strategy == "seasonal_mean":
        out = _seasonal_mean(v, m)
        labels[mask] = "seasonal_mean"
    elif strategy == "ffill":
        s = pd.Series(v)
        filled = s.ffill().bfill()          # bfill handles leading NaNs ffill can't reach
        out = filled.to_numpy()
        labels[mask] = "ffill"
        labels[mask & s.ffill().isna().to_numpy()] = "bfill"  # relabel leading positions
    elif strategy == "bfill":
        s = pd.Series(v)
        f = s.bfill()
        labels[mask] = "bfill"
        labels[mask & f.isna().to_numpy()] = "ffill"         
        out = f.ffill().to_numpy()
    elif strategy == "auto":
        observed = v[~mask]
        if len(observed) and np.mean(observed == 0) > AUTO_ZERO_SHARE:
            out = np.where(mask, 0.0, v)
            labels[mask] = "zero"
        else:
            lin, sea = _linear(v), _seasonal_mean(v, m)
            out = v.copy()
            edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
            for a, b in zip(edges[::2], edges[1::2]):          
                interior = a > 0 and b < len(v)
                if (b - a) <= AUTO_MAX_LINEAR_GAP and interior:
                    out[a:b], labels[a:b] = lin[a:b], "linear"
                else:
                    out[a:b], labels[a:b] = sea[a:b], "seasonal_mean"
    else:
        raise ValueError(f"Unknown strategy {strategy!r}")
    return out, labels


def fill_missing(df: pd.DataFrame, schema: Schema, strategy: str = "auto") -> tuple:
    """Make every series regular and fill the gaps.

    Returns (long_df[unique_id, ds, y], FillSummary).
    strategy: auto | ffill | bfill | linear | seasonal_mean | zero | drop
    """
    if strategy not in FILL_STRATEGIES:
        raise ValueError(f"strategy must be one of {FILL_STRATEGIES}")
    long = to_long(df, schema)
    summary = FillSummary(strategy=strategy, n_series=long["unique_id"].nunique())
    by_method: Counter = Counter()
    parts = []

    for uid, g in long.groupby("unique_id", sort=True):
        if strategy == "drop":
            kept = g.dropna(subset=["y"])
            n_gap = len(g) - len(kept)
            grid = _grid(g["ds"].min(), g["ds"].max(), schema.freq)
            gaps_in_time = len(grid) - len(kept)
            if gaps_in_time > 0:
                summary.regular = False
            by_method["drop"] += n_gap
            summary.n_filled += n_gap
            parts.append(kept.assign(unique_id=uid)[["unique_id", "ds", "y"]])
            continue

        grid = _grid(g["ds"].min(), g["ds"].max(), schema.freq)
        s = g.set_index("ds")["y"]
        on_grid = s.index.isin(grid)
        summary.misaligned_dropped += int((~on_grid).sum())
        s = s[on_grid].reindex(grid)
        summary.rows_added += int(len(grid) - on_grid.sum())
        values, labels = _fill_series(s.to_numpy(float), strategy, schema.season_length)
        for lab, k in Counter(labels[labels != ""]).items():
            by_method[lab] += k
        summary.n_filled += int((labels != "").sum())
        parts.append(pd.DataFrame({"unique_id": uid, "ds": grid, "y": values}))

    out = pd.concat(parts, ignore_index=True) if parts else long
    summary.by_method = dict(by_method)
    return out, summary
