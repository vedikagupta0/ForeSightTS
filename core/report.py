"""core/report.py — files the user can take away: a forecast CSV and a one-file HTML report.

The HTML report is self-contained except for the Plotly script, which is loaded from Plotly's CDN
(keeps the file small). Everything that comes from data or from the AI is HTML-escaped by Jinja2
(autoescape on), so a dataset name or an AI sentence can never inject markup into the report.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment, select_autoescape

from .llm import DISCLAIMER

MAX_CHART_SERIES = 6        

_TEMPLATE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{{ title }}</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1f2933;line-height:1.5}
 h1{margin-bottom:0} .meta{color:#667}
 table{border-collapse:collapse;width:100%;font-size:.9rem} th,td{border-bottom:1px solid #ddd;padding:.35rem .5rem;text-align:right}
 th:first-child,td:first-child{text-align:left} tr.best{background:#eef7ee}
 .card{border:1px solid #ddd;border-radius:8px;padding:.6rem .9rem;margin:.5rem 0}
 .good{border-left:5px solid #2e8b57}.watch{border-left:5px solid #d4a017}.risk{border-left:5px solid #c0392b}
 pre{background:#f5f5f5;padding:.7rem;overflow:auto} .disc{background:#fff8e1;border:1px solid #f0d98c;padding:.6rem .9rem;border-radius:8px}
</style></head><body>
<h1>{{ title }}</h1>
<p class="meta">Dataset: {{ dataset_name }} · generated {{ generated }} · horizon {{ horizon }} steps · best model: <b>{{ best_model }}</b>
{% if confidence %}· confidence: <b>{{ confidence }}</b>{% endif %}</p>

{% if recommendation %}<h2>Recommendation</h2><p>{{ recommendation }}</p>{% endif %}
{% if reasons %}<ul>{% for r in reasons %}<li>{{ r }}</li>{% endfor %}</ul>{% endif %}

<h2>Forecast</h2>{{ chart|safe }}
{% if scenario %}<p><b>Scenario applied:</b> {{ "%+.1f"|format(scenario.pct*100) }}% — total {{ "%.0f"|format(scenario.base_total) }}
 → {{ "%.0f"|format(scenario.scenario_total) }} ({{ "%+.1f"|format(scenario.delta_pct) }}%). This is arithmetic on the forecast, not a prediction of the event.</p>{% endif %}

<h2>Model leaderboard</h2>
<p>Lower MASE is better; 1.0 means "as good as repeating last season".</p>
<table><tr>{% for c in lb_cols %}<th>{{ c }}</th>{% endfor %}</tr>
{% for row in lb_rows %}<tr{% if row[1] == best_model %} class="best"{% endif %}>{% for v in row %}<td>{{ v }}</td>{% endfor %}</tr>{% endfor %}</table>

{% if verdicts %}<h2>Data diagnostics</h2>
{% for c in verdicts %}<div class="card {{ c.verdict }}"><b>{{ c.headline }}</b><br>{{ c.explanation }}<br><i>Next step: {{ c.action }}</i></div>{% endfor %}{% endif %}

<h2>How the data was prepared</h2>
<p>{{ fill_text }}</p>
{% if join_sql %}<p>Tables were joined with:</p><pre>{{ join_sql }}</pre>{% endif %}

<p class="disc">{{ disclaimer }}</p></body></html>"""

_env = Environment(autoescape=select_autoescape(default=True, default_for_string=True))
_LB_COLUMNS = ["rank", "model", "tier", "MASE", "MAE", "RMSE", "MAPE", "DirAcc", "lift_vs_snaive", "fit_seconds"]


def forecast_csv(fc: pd.DataFrame) -> bytes:
    """The forecast as CSV bytes: unique_id, ds, yhat and the 80% / 95% bounds."""
    return fc.to_csv(index=False).encode("utf-8")


def _chart(history: pd.DataFrame, fc: pd.DataFrame) -> str:
    top = history.groupby("unique_id")["y"].sum().abs().sort_values(ascending=False).head(MAX_CHART_SERIES).index
    fig = go.Figure()
    for uid in top:
        h = history[history["unique_id"] == uid].tail(max(3 * fc.groupby("unique_id").size().max(), 60))
        f = fc[fc["unique_id"] == uid]
        fig.add_scatter(x=h["ds"], y=h["y"], mode="lines", name=f"{uid} (actual)", legendgroup=str(uid))
        if {"lo95", "hi95"} <= set(f.columns):
            fig.add_scatter(x=list(f["ds"]) + list(f["ds"])[::-1], y=list(f["hi95"]) + list(f["lo95"])[::-1],
                            fill="toself", line={"width": 0}, opacity=0.2, hoverinfo="skip", showlegend=False,
                            legendgroup=str(uid))
        fig.add_scatter(x=f["ds"], y=f["yhat"], mode="lines", line={"dash": "dash"}, name=f"{uid} (forecast)",
                        legendgroup=str(uid))
    fig.update_layout(height=420, margin={"l": 40, "r": 10, "t": 10, "b": 40}, legend={"orientation": "h"})
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def html_report(ctx: dict) -> str:
    """Build the report from a dict with keys:
      required : history (long df), forecast, leaderboard, best_model, horizon
      optional : title, dataset_name, confidence, reasons, recommendation (text), verdicts (cards),
                 scenario (summary dict from forecast.apply_scenario), fill_text, join_sql
    """
    lb = ctx["leaderboard"]
    cols = [c for c in _LB_COLUMNS if c in lb.columns]
    rows = [[f"{v:.3f}" if isinstance(v, float) else v for v in rec] for rec in lb[cols].itertuples(index=False)]
    return _env.from_string(_TEMPLATE).render(
        title=ctx.get("title", "Forecast report"), dataset_name=ctx.get("dataset_name", ""),
        generated=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), horizon=ctx["horizon"],
        best_model=ctx["best_model"], confidence=ctx.get("confidence"), reasons=ctx.get("reasons"),
        recommendation=ctx.get("recommendation"), verdicts=ctx.get("verdicts"), scenario=ctx.get("scenario"),
        fill_text=ctx.get("fill_text", ""), join_sql=ctx.get("join_sql"), lb_cols=cols, lb_rows=rows,
        chart=_chart(ctx["history"], ctx["forecast"]), disclaimer=DISCLAIMER)
