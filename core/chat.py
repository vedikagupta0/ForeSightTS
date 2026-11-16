"""Chat threads: the saved memory of the AI assistant.

Every thread belongs to one person and is PRIVATE until its owner shares it with the workspace.
Messages are stored in Postgres, so history survives restarts and redeploys of the app.
Who may see what:
    your own threads                    always
    someone else's thread               only if it is shared, and you are a workspace member
    writing to a thread                 only its owner (a shared thread is read-only for the others)
This file only stores and reads messages; calling the LLM is core/llm.py's job.
"""
from __future__ import annotations

from typing import Optional

from sqlalchemy import func, or_, select

from core import store, workspace
from core.store import ChatMessage, ChatThread, Profile

CONTEXT_MESSAGES = 10          
TITLE_LENGTH = 60


def new_thread(ws_id, user_id, title: str = "New chat") -> ChatThread:
    workspace.require_role(ws_id, user_id)
    with store.session() as s:
        t = ChatThread(workspace_id=ws_id, owner_id=user_id, title=title.strip()[:TITLE_LENGTH] or "New chat")
        s.add(t)
        s.flush()
        return t


def list_threads(ws_id, user_id) -> list[dict]:
    """Your threads plus the ones others shared, newest activity first. `mine` tells the UI which is which."""
    workspace.require_role(ws_id, user_id)
    with store.session() as s:
        rows = s.execute(select(ChatThread, Profile.display_name)
                         .join(Profile, Profile.user_id == ChatThread.owner_id)
                         .where(ChatThread.workspace_id == ws_id,
                                or_(ChatThread.owner_id == user_id, ChatThread.shared.is_(True)))
                         .order_by(ChatThread.updated_at.desc())).all()
        return [{"id": t.id, "title": t.title, "shared": t.shared, "owner": name,
                 "mine": t.owner_id == store.as_uuid(user_id), "updated_at": t.updated_at} for t, name in rows]


def _thread_for_read(s, thread_id, user_id) -> ChatThread:
    """The thread, if this user may read it; otherwise PermissionError (also for unknown ids, so nobody
    can probe which thread ids exist)."""
    user_id = store.as_uuid(user_id)
    t = s.get(ChatThread, thread_id)
    if t is None:
        raise PermissionError("You cannot open this chat.")
    if t.owner_id != user_id:
        if not t.shared or workspace.get_role(t.workspace_id, user_id) is None:
            raise PermissionError("You cannot open this chat.")
    elif workspace.get_role(t.workspace_id, user_id) is None:       
        raise PermissionError("You cannot open this chat.")
    return t


def messages(thread_id, user_id) -> list[dict]:
    """Full conversation: [{'role', 'content', 'tools_used', 'created_at'}], oldest first."""
    with store.session() as s:
        _thread_for_read(s, thread_id, user_id)
        rows = s.scalars(select(ChatMessage).where(ChatMessage.thread_id == thread_id).order_by(ChatMessage.id))
        return [{"role": m.role, "content": m.content, "tools_used": m.tools_used, "created_at": m.created_at}
                for m in rows]


def append(thread_id, user_id, role: str, content: str, tools_used: Optional[list] = None) -> None:
    """Add a message. Only the thread's owner may write, and the first user message names the thread."""
    if role not in ("user", "assistant"):
        raise ValueError("role must be 'user' or 'assistant'")
    with store.session() as s:
        t = _thread_for_read(s, thread_id, user_id)
        if t.owner_id != store.as_uuid(user_id):
            raise PermissionError("Shared chats are read-only for everyone but their owner.")
        if role == "user" and t.title == "New chat":
            t.title = content.strip().replace("\n", " ")[:TITLE_LENGTH] or "New chat"
        s.add(ChatMessage(thread_id=thread_id, role=role, content=content, tools_used=tools_used or []))
        t.updated_at = func.now()


def context(thread_id, user_id, n: int = CONTEXT_MESSAGES) -> list[dict]:
    """The last `n` messages in the shape LLM APIs expect: [{'role', 'content'}], oldest first."""
    with store.session() as s:
        _thread_for_read(s, thread_id, user_id)
        rows = s.scalars(select(ChatMessage).where(ChatMessage.thread_id == thread_id)
                         .order_by(ChatMessage.id.desc()).limit(n)).all()
    return [{"role": m.role, "content": m.content} for m in reversed(rows)]


def set_shared(thread_id, user_id, shared: bool) -> None:
    """Share with the whole workspace (read-only for them) or make private again. Owner only."""
    with store.session() as s:
        t = _thread_for_read(s, thread_id, user_id)
        if t.owner_id != store.as_uuid(user_id):
            raise PermissionError("Only the owner can change sharing.")
        t.shared = shared


def delete_thread(thread_id, user_id) -> None:
    """Owner only; the messages go with it (database cascade)."""
    with store.session() as s:
        t = _thread_for_read(s, thread_id, user_id)
        if t.owner_id != store.as_uuid(user_id):
            raise PermissionError("Only the owner can delete a chat.")
        s.delete(t)
