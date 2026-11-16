"""Workspaces, members and roles: who may do what.

Roles, lowest to highest:
    viewer  read datasets and results, ask the AI, download
    editor  + upload / clean / delete datasets, run models
    owner   + manage members and roles, rotate the share code, export, delete the workspace

The app connects to Postgres with a role that bypasses row-level security, so THIS file is the real
gatekeeper: every action calls `require_role` first. (The RLS policies in schema.sql only protect the
public REST API.) A user who is not a member gets PermissionError, the same as a too-low role.
"""
from __future__ import annotations

import io
import secrets
import time
import zipfile
from collections import defaultdict
from typing import Optional

import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError

from core import storage, store
from core.store import Dataset, Member, Profile, Run, Workspace

ROLES = {"viewer": 1, "editor": 2, "owner": 3}
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"     
CODE_LENGTH = 8
MAX_JOIN_FAILURES = 5                                 
JOIN_WINDOW_SECONDS = 600                              
_failed_joins: dict = defaultdict(list)                 

# ======================================================================================= profile
def ensure_profile(user_id, email: Optional[str], name: Optional[str]) -> None:
    """Create or refresh the `profiles` row for a signed-in user (called right after login)."""
    display = (name or (email or "").split("@")[0] or "User").strip()
    with store.session() as s:
        stmt = pg_insert(Profile).values(user_id=user_id, display_name=display, email=email)
        s.execute(stmt.on_conflict_do_update(index_elements=[Profile.user_id],
                                             set_={"display_name": display, "email": email}))


# ======================================================================================= access control
def get_role(ws_id, user_id) -> Optional[str]:
    with store.session() as s:
        return s.scalar(select(Member.role).where(Member.workspace_id == ws_id, Member.user_id == user_id))


def require_role(ws_id, user_id, minimum: str = "viewer") -> str:
    """Return the user's role, or raise PermissionError if they are not a member or the role is too low."""
    role = get_role(ws_id, user_id)
    if role is None or ROLES[role] < ROLES[minimum]:
        raise PermissionError(f"This needs the '{minimum}' role in the workspace.")
    return role


# ======================================================================================= create / join
def _new_code() -> str:
    return "".join(secrets.choice(CODE_ALPHABET) for _ in range(CODE_LENGTH))


def create(user_id, name: str) -> Workspace:
    """New workspace; the creator becomes its owner."""
    name = name.strip()
    if not name:
        raise ValueError("Give the workspace a name.")
    for _ in range(10):                                  
        try:
            with store.session() as s:
                ws = Workspace(name=name[:80], code=_new_code(), created_by=user_id)
                s.add(ws)
                s.flush()
                s.add(Member(workspace_id=ws.id, user_id=user_id, role="owner"))
            return ws
        except IntegrityError:
            continue
    raise RuntimeError("Could not generate a unique share code; try again.")


def join(user_id, code: str) -> Workspace:
    """Join with a share code, getting the workspace's default role. Someone already inside keeps their
    current role (so an owner cannot demote themselves by re-entering the code). Wrong codes are throttled."""
    now = time.time()
    recent = [t for t in _failed_joins[user_id] if now - t < JOIN_WINDOW_SECONDS]
    _failed_joins[user_id] = recent
    if len(recent) >= MAX_JOIN_FAILURES:
        raise PermissionError("Too many wrong codes. Wait a few minutes and try again.")
    with store.session() as s:
        ws = s.scalar(select(Workspace).where(Workspace.code == code.strip().upper()))
        if ws is None:
            _failed_joins[user_id].append(now)
            raise LookupError("No workspace has that code.")
        s.execute(pg_insert(Member).values(workspace_id=ws.id, user_id=user_id, role=ws.default_role)
                  .on_conflict_do_nothing())
        return ws


def list_for_user(user_id) -> list[tuple[Workspace, str]]:
    """The user's workspaces as (workspace, role), oldest first."""
    with store.session() as s:
        rows = s.execute(select(Workspace, Member.role).join(Member, Member.workspace_id == Workspace.id)
                         .where(Member.user_id == user_id).order_by(Workspace.created_at)).all()
        return [(w, r) for w, r in rows]


def get(ws_id, user_id) -> Workspace:
    require_role(ws_id, user_id)
    with store.session() as s:
        return s.get(Workspace, ws_id)


# ======================================================================================= members
def members(ws_id, user_id) -> list[dict]:
    require_role(ws_id, user_id)
    with store.session() as s:
        rows = s.execute(select(Member.user_id, Member.role, Member.joined_at, Profile.display_name, Profile.email)
                         .join(Profile, Profile.user_id == Member.user_id)
                         .where(Member.workspace_id == ws_id).order_by(Member.joined_at)).all()
        return [dict(r._mapping) for r in rows]


def _lock_and_count_owners(s, ws_id) -> int:
    """Lock the workspace row so two simultaneous demotions cannot both pass the 'last owner' check."""
    s.execute(text("SELECT 1 FROM workspaces WHERE id = :w FOR UPDATE"), {"w": ws_id})
    return s.execute(text("SELECT count(*) FROM members WHERE workspace_id = :w AND role = 'owner'"),
                     {"w": ws_id}).scalar_one()


def set_role(ws_id, actor_id, target_id, role: str) -> None:
    """Owner changes someone's role. A workspace always keeps at least one owner."""
    if role not in ROLES:
        raise ValueError(f"Unknown role: {role}")
    require_role(ws_id, actor_id, "owner")
    with store.session() as s:
        owners = _lock_and_count_owners(s, ws_id)
        member = s.get(Member, (ws_id, target_id))
        if member is None:
            raise LookupError("That person is not in this workspace.")
        if member.role == "owner" and role != "owner" and owners <= 1:
            raise ValueError("A workspace needs at least one owner. Make someone else an owner first.")
        member.role = role


def remove_member(ws_id, actor_id, target_id) -> None:
    """An owner can remove anyone; anyone can remove themselves (leave). The last owner cannot leave."""
    if store.as_uuid(actor_id) != store.as_uuid(target_id):
        require_role(ws_id, actor_id, "owner")
    with store.session() as s:
        owners = _lock_and_count_owners(s, ws_id)
        member = s.get(Member, (ws_id, target_id))
        if member is None:
            raise LookupError("That person is not in this workspace.")
        if member.role == "owner" and owners <= 1:
            raise ValueError("The last owner cannot leave. Delete the workspace or make someone else an owner.")
        s.delete(member)


def set_default_role(ws_id, actor_id, role: str) -> None:
    """What new joiners get: 'viewer' or 'editor'. (Owners are only ever made by an existing owner.)"""
    if role not in ("viewer", "editor"):
        raise ValueError("Default role must be 'viewer' or 'editor'.")
    require_role(ws_id, actor_id, "owner")
    with store.session() as s:
        s.get(Workspace, ws_id).default_role = role


def rotate_code(ws_id, actor_id) -> str:
    """Replace the share code (e.g. after it leaked). Existing members are unaffected."""
    require_role(ws_id, actor_id, "owner")
    for _ in range(10):
        try:
            with store.session() as s:
                s.get(Workspace, ws_id).code = new = _new_code()
            return new
        except IntegrityError:
            continue
    raise RuntimeError("Could not generate a unique share code; try again.")


# ======================================================================================= history
def history(ws_id, user_id, limit: int = 50) -> list[dict]:
    """Who did what, newest first: dataset uploads/versions and model runs. Enough to answer
    'who changed the data?' without a separate audit table."""
    require_role(ws_id, user_id)
    with store.session() as s:
        events = [{"at": d.created_at, "who": who, "what": f"{'uploaded' if d.kind == 'raw' else 'prepared'} "
                   f"dataset '{d.name}'" + (f" (v{d.version})" if d.kind == "prepared" else "")}
                  for d, who in s.execute(select(Dataset, Profile.display_name)
                                          .outerjoin(Profile, Profile.user_id == Dataset.created_by)
                                          .where(Dataset.workspace_id == ws_id)
                                          .order_by(Dataset.created_at.desc()).limit(limit)).all()]
        events += [{"at": r.created_at, "who": who, "what": f"ran a backtest (best: {r.best_model})"}
                   for r, who in s.execute(select(Run, Profile.display_name)
                                           .outerjoin(Profile, Profile.user_id == Run.run_by)
                                           .where(Run.workspace_id == ws_id)
                                           .order_by(Run.created_at.desc()).limit(limit)).all()]
    events.sort(key=lambda e: e["at"], reverse=True)
    return [{**e, "who": e["who"] or "(deleted user)"} for e in events[:limit]]


# ======================================================================================= export / delete
def export(ws_id, actor_id) -> bytes:
    """A zip of everything in the workspace: dataset Parquet files plus CSVs of the runs, metrics, forecasts and
    chats. The free database has no automatic backups, so owners are expected to download this now and then."""
    require_role(ws_id, actor_id, "owner")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for d in store.list_datasets(ws_id):
            z.write(storage.fetch(d.storage_path), f"datasets/{d.name}_{str(d.id)[:8]}.parquet")
        with store.session() as s:
            con = s.connection()
            tables = {
                "datasets.csv": ("SELECT id, name, kind, parent_id, version, params, schema_json, fill_summary, "
                                 "join_sql, n_rows, created_by, created_at FROM datasets WHERE workspace_id = :w"),
                "runs.csv": "SELECT * FROM runs WHERE workspace_id = :w",
                "metrics.csv": "SELECT m.* FROM metrics m JOIN runs r ON r.id = m.run_id WHERE r.workspace_id = :w",
                "forecasts.csv": "SELECT f.* FROM forecasts f JOIN runs r ON r.id = f.run_id WHERE r.workspace_id = :w",
                "chat_threads.csv": "SELECT * FROM chat_threads WHERE workspace_id = :w",
                "chat_messages.csv": ("SELECT m.* FROM chat_messages m JOIN chat_threads t ON t.id = m.thread_id "
                                      "WHERE t.workspace_id = :w ORDER BY m.id"),
            }
            for filename, sql in tables.items():
                z.writestr(filename, pd.read_sql(text(sql), con, params={"w": ws_id}).to_csv(index=False))
    return buf.getvalue()


def delete(ws_id, actor_id) -> None:
    """Delete the workspace and all its data, then its files in Storage (database cascades do the rest).
    If the Storage call fails the database is already clean; the leftover files are just unreferenced."""
    require_role(ws_id, actor_id, "owner")
    paths = [d.storage_path for d in store.list_datasets(ws_id)]
    with store.session() as s:
        s.execute(text("DELETE FROM workspaces WHERE id = :w"), {"w": ws_id})
    storage.delete(paths)
