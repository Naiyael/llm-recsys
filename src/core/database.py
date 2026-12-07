"""Lightweight SQLite (WAL) persistence for LLM cache, versioned personas, and live feedback."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.core.config import get_config


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class LocalDatabase:
    def __init__(self, db_path: Path | None = None) -> None:
        cfg = get_config()
        self.db_path = db_path or cfg.paths.sqlite_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0.0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS user_personas (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    trigger_reason TEXT NOT NULL,
                    persona_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    UNIQUE(user_id, version)
                );
                CREATE INDEX IF NOT EXISTS idx_user_personas_uid ON user_personas(user_id, version DESC);

                CREATE TABLE IF NOT EXISTS user_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    note TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_user_feedback_uid ON user_feedback(user_id, created_at DESC);

                CREATE TABLE IF NOT EXISTS chat_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_history_uid ON chat_history(user_id, id ASC);
                """
            )

    # --- LLM Cache ---
    def get_llm_cache(self, cache_key: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT response_text, prompt_tokens, completion_tokens, latency_ms, model FROM llm_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            return dict(row) if row else None

    def set_llm_cache(
        self,
        cache_key: str,
        model: str,
        task_type: str,
        response_text: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        latency_ms: float = 0.0,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                (cache_key, model, task_type, response_text, prompt_tokens, completion_tokens, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (cache_key, model, task_type, response_text, prompt_tokens, completion_tokens, latency_ms, _utc_now()),
            )

    # --- Versioned Personas ---
    def save_persona_version(self, user_id: str, persona_dict: dict[str, Any], trigger_reason: str) -> int:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_v FROM user_personas WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            next_version = int(row["max_v"]) + 1
            conn.execute(
                """
                INSERT INTO user_personas (user_id, version, trigger_reason, persona_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, next_version, trigger_reason, json.dumps(persona_dict, ensure_ascii=False), _utc_now()),
            )
            return next_version

    def get_latest_persona(self, user_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute(
                """
                SELECT version, trigger_reason, persona_json, created_at
                FROM user_personas
                WHERE user_id = ?
                ORDER BY version DESC LIMIT 1
                """,
                (user_id,),
            ).fetchone()
            if not row:
                return None
            return {
                "version": row["version"],
                "trigger_reason": row["trigger_reason"],
                "created_at": row["created_at"],
                "persona": json.loads(row["persona_json"]),
            }

    def get_persona_history(self, user_id: str, limit: int = 10) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT version, trigger_reason, persona_json, created_at
                FROM user_personas
                WHERE user_id = ?
                ORDER BY version DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [
                {
                    "version": r["version"],
                    "trigger_reason": r["trigger_reason"],
                    "created_at": r["created_at"],
                    "persona": json.loads(r["persona_json"]),
                }
                for r in rows
            ]

    def list_cached_persona_user_ids(self) -> list[str]:
        with self.connect() as conn:
            rows = conn.execute("SELECT DISTINCT user_id FROM user_personas").fetchall()
            return [r["user_id"] for r in rows]

    # --- Live User Feedback ---
    def add_feedback(self, user_id: str, item_id: str, action: str, note: str = "") -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO user_feedback (user_id, item_id, action, note, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, item_id, action, note, _utc_now()),
            )

    def get_user_feedback(self, user_id: str, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT item_id, action, note, created_at
                FROM user_feedback
                WHERE user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def clear_user_feedback(self, user_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM user_feedback WHERE user_id = ?", (user_id,))

    # --- Chat History ---
    def add_chat_message(self, user_id: str, role: str, content: str, metadata: dict[str, Any] | None = None) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_history (user_id, role, content, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (user_id, role, content, json.dumps(metadata or {}, ensure_ascii=False), _utc_now()),
            )

    def get_chat_history(self, user_id: str, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, metadata_json, created_at
                FROM chat_history
                WHERE user_id = ?
                ORDER BY id DESC LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
            out = [
                {
                    "role": r["role"],
                    "content": r["content"],
                    "metadata": json.loads(r["metadata_json"] or "{}"),
                    "created_at": r["created_at"],
                }
                for r in reversed(rows)
            ]
            return out
