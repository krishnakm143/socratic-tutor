"""SQLite persistence for learners, per-skill mastery, sessions and the attempt log.

The LangGraph checkpointer owns the *conversation* state of a session (pending
question, hint level); this store owns the durable *learner model* that outlives
sessions (BKT mastery per skill, every graded first attempt).
"""
from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS learners (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS mastery (
    learner_id TEXT NOT NULL REFERENCES learners(id),
    skill_id TEXT NOT NULL,
    p_mastery REAL NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    correct INTEGER NOT NULL DEFAULT 0,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (learner_id, skill_id)
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    learner_id TEXT NOT NULL REFERENCES learners(id),
    policy TEXT NOT NULL,
    max_questions INTEGER NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    learner_id TEXT NOT NULL,
    skill_id TEXT NOT NULL,
    item_id TEXT NOT NULL,
    answer TEXT,
    correct INTEGER NOT NULL,
    hints_used INTEGER NOT NULL,
    p_before REAL NOT NULL,
    p_after REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_attempts_learner ON attempts(learner_id, id);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._tx() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _tx(self):
        with self._lock:
            try:
                yield self._conn
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    # ---------------------------------------------------------------- learners
    def ensure_learner(self, learner_id: str) -> None:
        with self._tx() as c:
            c.execute("INSERT OR IGNORE INTO learners(id, created_at) VALUES (?, ?)", (learner_id, _now()))

    def learner_exists(self, learner_id: str) -> bool:
        with self._tx() as c:
            return c.execute("SELECT 1 FROM learners WHERE id=?", (learner_id,)).fetchone() is not None

    def get_mastery(self, learner_id: str) -> dict[str, dict]:
        with self._tx() as c:
            rows = c.execute(
                "SELECT skill_id, p_mastery, attempts, correct FROM mastery WHERE learner_id=?", (learner_id,)
            ).fetchall()
        return {r["skill_id"]: dict(r) for r in rows}

    def set_mastery(self, learner_id: str, skill_id: str, p: float, correct: bool) -> None:
        with self._tx() as c:
            c.execute(
                """INSERT INTO mastery(learner_id, skill_id, p_mastery, attempts, correct, updated_at)
                   VALUES (?, ?, ?, 1, ?, ?)
                   ON CONFLICT(learner_id, skill_id) DO UPDATE SET
                     p_mastery=excluded.p_mastery, attempts=attempts+1,
                     correct=correct+excluded.correct, updated_at=excluded.updated_at""",
                (learner_id, skill_id, p, int(correct), _now()),
            )

    def set_beliefs(self, learner_id: str, beliefs: dict[str, float]) -> None:
        """Update P(mastery) for skills that were *not* practised (evidence propagated over the DAG):
        attempt and correct counters stay as they are."""
        if not beliefs:
            return
        now = _now()
        with self._tx() as c:
            c.executemany(
                """INSERT INTO mastery(learner_id, skill_id, p_mastery, attempts, correct, updated_at)
                   VALUES (?, ?, ?, 0, 0, ?)
                   ON CONFLICT(learner_id, skill_id) DO UPDATE SET
                     p_mastery=excluded.p_mastery, updated_at=excluded.updated_at""",
                [(learner_id, skill, float(p), now) for skill, p in beliefs.items()],
            )

    # ---------------------------------------------------------------- sessions
    def create_session(self, session_id: str, learner_id: str, policy: str, max_questions: int) -> None:
        now = _now()
        with self._tx() as c:
            c.execute(
                "INSERT INTO sessions(id, learner_id, policy, max_questions, status, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 'active', ?, ?)",
                (session_id, learner_id, policy, max_questions, now, now),
            )

    def get_session(self, session_id: str) -> dict | None:
        with self._tx() as c:
            row = c.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None

    def set_session_status(self, session_id: str, status: str) -> None:
        with self._tx() as c:
            c.execute("UPDATE sessions SET status=?, updated_at=? WHERE id=?", (status, _now(), session_id))

    # ---------------------------------------------------------------- attempts
    def log_attempt(self, *, session_id: str, learner_id: str, skill_id: str, item_id: str, answer: str,
                    correct: bool, hints_used: int, p_before: float, p_after: float) -> None:
        with self._tx() as c:
            c.execute(
                "INSERT INTO attempts(session_id, learner_id, skill_id, item_id, answer, correct, hints_used,"
                " p_before, p_after, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (session_id, learner_id, skill_id, item_id, answer, int(correct), hints_used,
                 p_before, p_after, _now()),
            )

    def history(self, learner_id: str) -> list[tuple[str, bool]]:
        with self._tx() as c:
            rows = c.execute(
                "SELECT skill_id, correct FROM attempts WHERE learner_id=? ORDER BY id", (learner_id,)
            ).fetchall()
        return [(r["skill_id"], bool(r["correct"])) for r in rows]

    def attempt_log(self, learner_id: str) -> list[dict]:
        with self._tx() as c:
            rows = c.execute(
                "SELECT session_id, skill_id, item_id, correct, hints_used, p_before, p_after FROM attempts"
                " WHERE learner_id=? ORDER BY id", (learner_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def seen_items(self, learner_id: str) -> set[str]:
        with self._tx() as c:
            rows = c.execute("SELECT DISTINCT item_id FROM attempts WHERE learner_id=?", (learner_id,)).fetchall()
        return {r["item_id"] for r in rows}
