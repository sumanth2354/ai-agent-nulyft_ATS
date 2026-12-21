"""
Versioned database migrations for CO-PILOT persistent chat history.

Creates ONLY new `ats_`-prefixed objects in the existing `public` schema.
Existing ATS business tables are never altered or written to.

Usage (from the project folder, with the venv active):
    python migration.py            # apply pending migrations
    python migration.py --status   # show applied / pending versions
    python migration.py --down 001 # roll back one version (drops its chat tables!)

Applied versions are recorded in `public.ats_schema_migrations` (the existing
`schema_migrations` table belongs to the ATS application and is not touched).
"""

from __future__ import annotations

import hashlib
import sys

from sqlalchemy import text

from database import engine

MIGRATIONS_TABLE = "ats_schema_migrations"

# Each migration: (version, name, up_sql, down_sql). Never edit an applied
# migration; add a new version instead (checksums are verified).
MIGRATIONS: list[tuple[str, str, str, str]] = [
    (
        "001",
        "create_ats_chat_threads_and_messages",
        """
        -- Conversation threads: one row per chat, owned by one user.
        CREATE TABLE IF NOT EXISTS public.ats_chat_threads (
            thread_id                  UUID         PRIMARY KEY DEFAULT gen_random_uuid(),
            -- The app has no staff login yet, so this holds the backend-derived
            -- identity: 'dev:<sha256 of session cookie>' or later 'staff:<staff_users.id>'.
            user_id                    VARCHAR(128) NOT NULL,
            title                      VARCHAR(255) NOT NULL DEFAULT 'New chat',
            -- default = placeholder, auto = generated from first question, manual = renamed by user
            title_source               VARCHAR(16)  NOT NULL DEFAULT 'default',
            -- Rolling summary of older messages used for LLM context management.
            context_summary            TEXT,
            summary_through_message_id BIGINT,
            created_at                 TIMESTAMPTZ  NOT NULL DEFAULT now(),
            updated_at                 TIMESTAMPTZ  NOT NULL DEFAULT now(),
            CONSTRAINT ats_chat_threads_title_not_blank CHECK (btrim(title) <> ''),
            CONSTRAINT ats_chat_threads_title_source_chk
                CHECK (title_source IN ('default', 'auto', 'manual')),
            CONSTRAINT ats_chat_threads_user_id_not_blank CHECK (btrim(user_id) <> '')
        );

        -- Conversation listing: a user's chats, most recently active first.
        CREATE INDEX IF NOT EXISTS ats_chat_threads_user_updated_idx
            ON public.ats_chat_threads (user_id, updated_at DESC, thread_id);

        -- Messages: full displayed history. Deleting a thread deletes its messages.
        CREATE TABLE IF NOT EXISTS public.ats_chat_messages (
            id          BIGINT      GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            thread_id   UUID        NOT NULL
                        REFERENCES public.ats_chat_threads (thread_id) ON DELETE CASCADE,
            role        VARCHAR(16) NOT NULL,
            content     TEXT        NOT NULL,
            -- Client-supplied idempotency key: a retried submission reuses it, so
            -- the same user question / assistant answer is never stored twice.
            request_id  UUID,
            created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ats_chat_messages_role_chk CHECK (role IN ('user', 'assistant')),
            CONSTRAINT ats_chat_messages_content_not_empty CHECK (length(content) > 0)
        );

        -- Chronological retrieval per thread (id is monotonic).
        CREATE INDEX IF NOT EXISTS ats_chat_messages_thread_id_idx
            ON public.ats_chat_messages (thread_id, id);

        -- Duplicate-submission guard: one user + one assistant message per request.
        CREATE UNIQUE INDEX IF NOT EXISTS ats_chat_messages_request_uq
            ON public.ats_chat_messages (thread_id, request_id, role)
            WHERE request_id IS NOT NULL;
        """,
        """
        DROP TABLE IF EXISTS public.ats_chat_messages;
        DROP TABLE IF EXISTS public.ats_chat_threads;
        """,
    ),
]


def _checksum(sql: str) -> str:
    return hashlib.sha256(sql.strip().encode("utf-8")).hexdigest()


def _ensure_migrations_table(conn) -> None:
    conn.execute(
        text(
            f"""
            CREATE TABLE IF NOT EXISTS public.{MIGRATIONS_TABLE} (
                version    VARCHAR(32)  PRIMARY KEY,
                name       VARCHAR(255) NOT NULL,
                checksum   CHAR(64)     NOT NULL,
                applied_at TIMESTAMPTZ  NOT NULL DEFAULT now()
            )
            """
        )
    )


def _applied(conn) -> dict[str, str]:
    rows = conn.execute(text(f"SELECT version, checksum FROM public.{MIGRATIONS_TABLE}")).fetchall()
    return {r[0]: r[1] for r in rows}


def migrate() -> list[str]:
    """Apply pending migrations, each in its own transaction. Returns applied versions."""
    newly_applied: list[str] = []
    with engine.begin() as conn:
        _ensure_migrations_table(conn)
    for version, name, up_sql, _down in MIGRATIONS:
        with engine.begin() as conn:
            # Serialize concurrent migration runs.
            conn.execute(text("SELECT pg_advisory_xact_lock(hashtext('ats_chat_migrations'))"))
            applied = _applied(conn)
            if version in applied:
                if applied[version] != _checksum(up_sql):
                    raise RuntimeError(
                        f"Migration {version} was modified after being applied. "
                        "Create a new migration version instead."
                    )
                continue
            conn.exec_driver_sql(up_sql)
            conn.execute(
                text(
                    f"INSERT INTO public.{MIGRATIONS_TABLE} (version, name, checksum) "
                    "VALUES (:v, :n, :c)"
                ),
                {"v": version, "n": name, "c": _checksum(up_sql)},
            )
            newly_applied.append(version)
    return newly_applied


def rollback(version: str) -> None:
    match = [m for m in MIGRATIONS if m[0] == version]
    if not match:
        raise SystemExit(f"Unknown migration version: {version}")
    _v, _n, _up, down_sql = match[0]
    with engine.begin() as conn:
        _ensure_migrations_table(conn)
        conn.exec_driver_sql(down_sql)
        conn.execute(text(f"DELETE FROM public.{MIGRATIONS_TABLE} WHERE version = :v"), {"v": version})


def status() -> None:
    with engine.begin() as conn:
        _ensure_migrations_table(conn)
        applied = _applied(conn)
    for version, name, _up, _down in MIGRATIONS:
        print(f"{version}  {'applied' if version in applied else 'PENDING':8}  {name}")


def chat_tables_ready() -> bool:
    """True when the chat tables exist (used by the app at startup)."""
    try:
        with engine.connect() as conn:
            return bool(
                conn.execute(
                    text(
                        "SELECT to_regclass('public.ats_chat_threads') IS NOT NULL "
                        "AND to_regclass('public.ats_chat_messages') IS NOT NULL"
                    )
                ).scalar()
            )
    except Exception:
        return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--status"]:
        status()
    elif args[:1] == ["--down"] and len(args) == 2:
        confirm = input(f"Roll back migration {args[1]} and DELETE its chat data? Type 'yes': ")
        if confirm.strip().lower() == "yes":
            rollback(args[1])
            print(f"Rolled back {args[1]}.")
    else:
        done = migrate()
        print("Applied: " + ", ".join(done) if done else "No pending migrations.")
        status()
