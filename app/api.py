"""app/api.py — thin REST API over core/. 

    GET  /api/health     database ping
    POST /api/forecast   run a backtest + forecast on a prepared dataset 

"""
from __future__ import annotations

import json
import threading
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from core import auth, models, pipeline, store

app = FastAPI(title="ForeSightTS API")
_slots = threading.BoundedSemaphore(2)      


class ForecastRequest(BaseModel):
    workspace_id: str
    dataset_id: str                           
    horizon: int = Field(14, ge=1, le=365)
    n_windows: int = Field(3, ge=1, le=10)
    models: Optional[list[str]] = None       


def get_user(authorization: str = Header(default="")) -> auth.AuthUser:
    """Read 'Authorization: Bearer <token>' and verify it. 401 if missing or invalid."""
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(401, "Send 'Authorization: Bearer <access token>'.")
    try:
        return auth.verify_jwt(token)
    except auth.AuthError as exc:
        raise HTTPException(401, str(exc)) from exc


@app.get("/api/health")
def health() -> dict:
    with store.session() as s:
        s.execute(text("SELECT 1"))
    return {"status": "ok"}


@app.post("/api/forecast")
def forecast(req: ForecastRequest, user: auth.AuthUser = Depends(get_user)) -> dict:
    unknown = [m for m in (req.models or []) if m not in models.CATALOG or not models.CATALOG[m][1]]
    if unknown:
        raise HTTPException(422, f"Unknown or unavailable models: {unknown}")
    if not _slots.acquire(blocking=False):
        raise HTTPException(429, "The server is busy with other forecasts. Try again in a minute.")
    try:
        out = pipeline.run_forecast_job(req.workspace_id, user.user_id, req.dataset_id, req.horizon, req.n_windows,
                                        req.models)
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        _slots.release()
    return {
        "run_id": str(out["run_id"]), "best_model": out["best_model"], "confidence": out["confidence"],
        "reasons": out["reasons"],
        "leaderboard": json.loads(out["result"].leaderboard.to_json(orient="records")),
        "forecast": json.loads(out["forecast"].to_json(orient="records", date_format="iso")),
        "disclaimer": "Statistical forecasts of your own data. They can be wrong; decisions and their outcomes are your responsibility.",
    }
