"""
PostgreSQL persistence for CO-PILOT conversation history.

Writes ONLY to `ats_chat_threads` and `ats_chat_messages` (see migration.py).
Every query is parameterized, and every thread lookup is scoped by the
backend-derived `user_id`, so one user can never read or change another's chats.
Message content is never logged.
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import text

from database import engine

DEFAULT_TITLE = "New chat"
MAX_TITLE_CHARS = 255


class ThreadNotFound(LookupError):
    """The thread does not exist or is not owned by the requesting user."""


def _iso(v: Any) -> Any:
    return v.isoformat() if isinstance(v, datetime) else v


def _thread_dict(row: Any) -> dict[str, Any]:
    return {
        "thread_id": str(row.thread_id),
        "title": row.title,
        "title_source": row.title_source,
        "created_at": _iso(row.created_at),
        "updated_at": _iso(row.updated_at),
    }


def _msg_dict(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "role": row.role,
        "content": row.content,
        "created_at": _iso(row.created_at),
    }


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


# ---------------------------------------------------------------- threads

def create_thread(user_id: str, thread_id: uuid.UUID | None = None) -> dict[str, Any]:
    tid = thread_id or uuid.uuid4()
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO ats_chat_threads (thread_id, user_id, title)
                VALUES (:tid, :uid, :title)
                RETURNING thread_id, title, title_source, created_at, updated_at
                """
            ),
            {"tid": tid, "uid": user_id, "title": DEFAULT_TITLE},
        ).one()
    return _thread_dict(row)


def get_thread(user_id: str, thread_id: uuid.UUID) -> dict[str, Any]:
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                SELECT thread_id, title, title_source, context_summary,
                       summary_through_message_id, created_at, updated_at
                FROM ats_chat_threads
                WHERE thread_id = :tid AND user_id = :uid
                """
            ),
            {"tid": thread_id, "uid": user_id},
        ).one_or_none()
    if row is None:
        raise ThreadNotFound()
    d = _thread_dict(row)
    d["context_summary"] = row.context_summary
    d["summary_through_message_id"] = row.summary_through_message_id
    return d


def list_threads(
    user_id: str, page: int = 1, page_size: int = 30, search: str | None = None
) -> dict[str, Any]:
    params: dict[str, Any] = {"uid": user_id}
    where = "t.user_id = :uid"
    if search:
        params["q"] = f"%{_escape_like(search)}%"
        # Match the title or any message in the conversation.
        where += """ AND (t.title ILIKE :q ESCAPE '\\'
                     OR EXISTS (SELECT 1 FROM ats_chat_messages m
                                WHERE m.thread_id = t.thread_id
                                  AND m.content ILIKE :q ESCAPE '\\'))"""
    params["limit"] = page_size
    params["offset"] = (page - 1) * page_size
    with engine.connect() as conn:
        total = conn.execute(
            text(f"SELECT count(*) FROM ats_chat_threads t WHERE {where}"), params
        ).scalar_one()
        rows = conn.execute(
            text(
                f"""
                SELECT t.thread_id, t.title, t.title_source, t.created_at, t.updated_at
                FROM ats_chat_threads t
                WHERE {where}
                ORDER BY t.updated_at DESC, t.thread_id
                LIMIT :limit OFFSET :offset
                """
            ),
            params,
        ).fetchall()
    return {
        "threads": [_thread_dict(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "has_more": params["offset"] + len(rows) < total,
    }


def rename_thread(user_id: str, thread_id: uuid.UUID, title: str) -> dict[str, Any]:
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                UPDATE ats_chat_threads
                SET title = :title, title_source = 'manual', updated_at = now()
                WHERE thread_id = :tid AND user_id = :uid
                RETURNING thread_id, title, title_source, created_at, updated_at
                """
            ),
            {"title": title[:MAX_TITLE_CHARS], "tid": thread_id, "uid": user_id},
        ).one_or_none()
    if row is None:
        raise ThreadNotFound()
    return _thread_dict(row)


def set_auto_title(user_id: str, thread_id: uuid.UUID, title: str) -> bool:
    """Set a generated title, never overwriting a manual (or earlier auto) title."""
    with engine.begin() as conn:
        res = conn.execute(
            text(
                """
                UPDATE ats_chat_threads SET title = :title, title_source = 'auto'
                WHERE thread_id = :tid AND user_id = :uid AND title_source = 'default'
                """
            ),
            {"title": title[:MAX_TITLE_CHARS], "tid": thread_id, "uid": user_id},
        )
    return res.rowcount > 0


def delete_thread(user_id: str, thread_id: uuid.UUID) -> None:
    with engine.begin() as conn:
        res = conn.execute(
            text("DELETE FROM ats_chat_threads WHERE thread_id = :tid AND user_id = :uid"),
            {"tid": thread_id, "uid": user_id},
        )
    if res.rowcount == 0:
        raise ThreadNotFound()


def save_summary(user_id: str, thread_id: uuid.UUID, summary: str, through_id: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                UPDATE ats_chat_threads
                SET context_summary = :s, summary_through_message_id = :mid
                WHERE thread_id = :tid AND user_id = :uid
                  AND COALESCE(summary_through_message_id, 0) < :mid
                """
            ),
            {"s": summary, "mid": through_id, "tid": thread_id, "uid": user_id},
        )


# ---------------------------------------------------------------- messages

def list_messages(
    user_id: str, thread_id: uuid.UUID, limit: int = 50, before_id: int | None = None
) -> dict[str, Any]:
    """Newest `limit` messages (older than `before_id`), returned oldest-first."""
    get_thread(user_id, thread_id)  # ownership check
    params: dict[str, Any] = {"tid": thread_id, "limit": limit + 1}
    cond = ""
    if before_id is not None:
        cond = "AND id < :before"
        params["before"] = before_id
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"""
                SELECT id, role, content, created_at FROM ats_chat_messages
                WHERE thread_id = :tid {cond}
                ORDER BY id DESC LIMIT :limit
                """
            ),
            params,
        ).fetchall()
    has_more = len(rows) > limit
    rows = list(reversed(rows[:limit]))
    return {
        "messages": [_msg_dict(r) for r in rows],
        "has_more": has_more,
        "next_before_id": rows[0].id if (rows and has_more) else None,
    }


def find_request_messages(thread_id: uuid.UUID, request_id: uuid.UUID) -> dict[str, dict[str, Any]]:
    """Messages already stored for an idempotency key, keyed by role."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT id, role, content, created_at FROM ats_chat_messages
                WHERE thread_id = :tid AND request_id = :rid
                """
            ),
            {"tid": thread_id, "rid": request_id},
        ).fetchall()
    return {r.role: _msg_dict(r) for r in rows}


def add_message(
    thread_id: uuid.UUID, role: str, content: str, request_id: uuid.UUID | None
) -> dict[str, Any]:
    """Insert a message and bump the thread's activity time. Idempotent per request_id."""
    with engine.begin() as conn:
        row = conn.execute(
            text(
                """
                INSERT INTO ats_chat_messages (thread_id, role, content, request_id)
                VALUES (:tid, :role, :content, :rid)
                ON CONFLICT (thread_id, request_id, role) WHERE request_id IS NOT NULL
                DO NOTHING
                RETURNING id, role, content, created_at
                """
            ),
            {"tid": thread_id, "role": role, "content": content, "rid": request_id},
        ).one_or_none()
        if row is None:  # duplicate submission: return the stored message
            row = conn.execute(
                text(
                    """
                    SELECT id, role, content, created_at FROM ats_chat_messages
                    WHERE thread_id = :tid AND request_id = :rid AND role = :role
                    """
                ),
                {"tid": thread_id, "rid": request_id, "role": role},
            ).one()
        conn.execute(
            text("UPDATE ats_chat_threads SET updated_at = now() WHERE thread_id = :tid"),
            {"tid": thread_id},
        )
    return _msg_dict(row)


def fetch_messages_range(
    thread_id: uuid.UUID,
    after_id: int | None,
    before_id: int,
    newest_first: bool,
    limit: int,
) -> list[dict[str, Any]]:
    """Messages with after_id < id < before_id, for context building."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"""
                SELECT id, role, content, created_at FROM ats_chat_messages
                WHERE thread_id = :tid AND id > :after AND id < :before
                ORDER BY id {'DESC' if newest_first else 'ASC'}
                LIMIT :limit
                """
            ),
            {"tid": thread_id, "after": after_id or 0, "before": before_id, "limit": limit},
        ).fetchall()
    return [_msg_dict(r) for r in rows]
