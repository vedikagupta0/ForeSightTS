"""core/features.py — SQL feature engineering for the ML forecasters.

Everything is built with DuckDB window functions over a long frame [unique_id, ds, y]:

  lag_k            y from k steps earlier                       LAG(y, k)
  roll_mean_w      mean of the previous w values                AVG(y) over w preceding rows
  roll_std_w       std of the previous w values                 STDDEV_SAMP(y) over w preceding rows
  calendar         day-of-week, month, day, week, hour, month-end, quarter-end
  is_holiday       1 if the date is a public holiday in `country`

No leakage: every rolling window ends at "1 PRECEDING", so the current row's y is never used.
A rolling feature is NULL until a full window of history exists.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import duckdb
import pandas as pd


@dataclass
class FeatureConfig:
    lags: tuple = (1, 2, 3, 7, 14, 28)
    windows: tuple = (7, 28)
    country: Optional[str] = "IN"      

    @property
    def lookback(self) -> int:
        """Rows of history needed before a row so that all its features exist."""
        return max(max(self.lags, default=1), max(self.windows, default=1))

    def feature_names(self) -> list:
        names = [f"lag_{k}" for k in self.lags]
        for w in self.windows:
            names += [f"roll_mean_{w}", f"roll_std_{w}"]
        return names + CALENDAR_COLUMNS

    @classmethod
    def default(cls, season_length: int, min_len: int, country: Optional[str] = "IN") -> "FeatureConfig":
        """Pick lags/windows that suit the seasonality and fit inside the shortest series."""
        m = max(1, int(season_length))
        cap = max(3, min(2 * m, min_len // 3))
        lags = sorted({k for k in (1, 2, 3, m, 2 * m) if 1 <= k <= cap}) or [1]
        windows = sorted({w for w in (m, 2 * m, 4) if 2 <= w <= cap}) or [2]
        return cls(tuple(lags), tuple(windows), country)


CALENDAR_COLUMNS = ["hour_of_day", "dow", "day_of_month", "month", "week_of_year",
                    "is_month_end", "is_quarter_end", "is_holiday"]


def holiday_table(dates: pd.Series, country: Optional[str]) -> pd.DataFrame:
    """One row per public holiday covering the data's years (+2 ahead for forecasting)."""
    empty = pd.DataFrame({"hds": pd.to_datetime([])})
    if not country:
        return empty
    try:
        import holidays
        years = range(int(dates.min().year) - 1, int(dates.max().year) + 3)
        days = holidays.country_holidays(country, years=years)
        return pd.DataFrame({"hds": pd.to_datetime(sorted(days.keys()))})
    except Exception:                  
        return empty


def feature_sql(cfg: FeatureConfig) -> str:
    """The SQL that builds all features from tables `ts` (long frame) and `hol` (holiday dates)."""
    exprs = ["unique_id", "ds", "y"]
    for k in cfg.lags:
        exprs.append(f"LAG(y, {k}) OVER (PARTITION BY unique_id ORDER BY ds) AS lag_{k}")
    for w in cfg.windows:
        frame = f"PARTITION BY unique_id ORDER BY ds ROWS BETWEEN {w} PRECEDING AND 1 PRECEDING"
        full = f"COUNT(y) OVER ({frame}) = {w}"
        exprs.append(f"CASE WHEN {full} THEN AVG(y) OVER ({frame}) END AS roll_mean_{w}")
        exprs.append(f"CASE WHEN {full} THEN STDDEV_SAMP(y) OVER ({frame}) END AS roll_std_{w}")
    exprs += [
        "hour(ds) AS hour_of_day",
        "isodow(CAST(ds AS DATE)) AS dow",
        "day(CAST(ds AS DATE)) AS day_of_month",
        "month(CAST(ds AS DATE)) AS month",
        "weekofyear(CAST(ds AS DATE)) AS week_of_year",
        "CAST(CAST(ds AS DATE) = last_day(CAST(ds AS DATE)) AS INTEGER) AS is_month_end",
        "CAST(CAST(ds AS DATE) = last_day(CAST(ds AS DATE)) AND month(CAST(ds AS DATE)) IN (3, 6, 9, 12) AS INTEGER) AS is_quarter_end",
        "CASE WHEN hol.hds IS NULL THEN 0 ELSE 1 END AS is_holiday",
    ]
    return ("SELECT " + ",\n       ".join(exprs)
            + "\nFROM ts LEFT JOIN hol ON CAST(ts.ds AS DATE) = hol.hds"
            + "\nORDER BY unique_id, ds")


def build(df: pd.DataFrame, cfg: FeatureConfig, dropna: bool = True) -> tuple:
    """Build the feature table.

    df      : long frame [unique_id, ds, y]; y may be NaN for future rows to be predicted
    dropna  : True for training (drop rows with missing target/features); False for prediction
    Returns (features DataFrame, SQL string).
    """
    con = duckdb.connect(":memory:")
    ts = df[["unique_id", "ds", "y"]].copy()
    ts["ds"] = pd.to_datetime(ts["ds"])
    con.register("ts", ts)
    con.register("hol", holiday_table(ts["ds"], cfg.country))
    sql = feature_sql(cfg)
    out = con.execute(sql).df()
    con.close()
    if dropna:
        out = out.dropna(subset=["y"] + cfg.feature_names()).reset_index(drop=True)
    return out, sql
