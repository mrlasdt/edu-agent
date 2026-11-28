"""
Attempt store for the IELTS mock: one local SQLite file, one user.

The clock is server-side: starting an attempt fixes `deadline_at`; the browser countdown is
only a display. An attempt is module-agnostic (`module` column) so later modules reuse it. The
database holds the candidate's essays, so it lives in the gitignored `ielts-local/` directory.
"""
from __future__ import annotations

import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

MODULE_WRITING_T2 = "ielts_writing_t2"
MODULE_READING = "ielts_reading"
MODULE_WRITING = "ielts_writing"  # Task 1 letter + Task 2 essay on one 60 minute clock
MODULE_LISTENING = "ielts_listening"
MODULE_SPEAKING = "ielts_speaking"
ALLOWED_S = 40 * 60  # Writing Task 2
READING_ALLOWED_S = 60 * 60  # General Training Reading (source in ielts/reading.py)
WRITING_ALLOWED_S = 60 * 60  # GT Writing, Task 1 + Task 2 (source in ielts/scoring.py)
LISTENING_ALLOWED_S = 30 * 60  # Listening (source in ielts/listening.py)
SPEAKING_ALLOWED_S = 20 * 60  # a test is 11-14 minutes, plus set-up (ielts/speaking.py)
ALLOWED_S_BY_MODULE = {
    MODULE_WRITING_T2: ALLOWED_S,
    MODULE_READING: READING_ALLOWED_S,
    MODULE_WRITING: WRITING_ALLOWED_S,
    MODULE_LISTENING: LISTENING_ALLOWED_S,
    MODULE_SPEAKING: SPEAKING_ALLOWED_S,
}
# A sample (quick test) sits a handful of real items on a short clock so a slice can be checked
# end to end in minutes. It is the same module on the same code path; only the clock differs.
SAMPLE_ALLOWED_S_BY_MODULE = {
    MODULE_READING: 3 * 60,
    MODULE_LISTENING: 210,  # the one recording runs 2:17, leaving about a minute to check answers
    MODULE_WRITING: 4 * 60,
}


def allowed_s_for(module: str, sample: bool) -> int:
    """The clock for a module attempt: the real time, or the short sample time."""
    return SAMPLE_ALLOWED_S_BY_MODULE[module] if sample else ALLOWED_S_BY_MODULE[module]


GRACE_S = 30  # network and clock slack before a submission counts as late
DRAFT_MAX_CHARS = 20_000

_SCHEMA = """
CREATE TABLE IF NOT EXISTS attempts (
    id TEXT PRIMARY KEY,
    module TEXT NOT NULL,
    prompt_id TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at REAL NOT NULL,
    started_at REAL,
    deadline_at REAL,
    submitted_at REAL,
    late INTEGER NOT NULL DEFAULT 0,
    draft_text TEXT NOT NULL DEFAULT '',
    draft_saved_at REAL,
    final_text TEXT,
    report_json TEXT,
    error TEXT,
    retryable INTEGER NOT NULL DEFAULT 0,
    graded_at REAL,
    sample INTEGER NOT NULL DEFAULT 0
)
"""

# A full mock is a parent record that links the attempts of its modules (the same attempts the
# standalone Reading and Writing pages use). Each link is set once, when that module's attempt is
# created; the module's status and band are read from the attempt, never copied here.
_MOCK_SCHEMA = """
CREATE TABLE IF NOT EXISTS mocks (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    reading_attempt_id TEXT,
    writing_attempt_id TEXT,
    listening_attempt_id TEXT,
    speaking_attempt_id TEXT,
    sample INTEGER NOT NULL DEFAULT 0
)
"""
MOCK_ATTEMPT_COLUMNS = {
    "listening": "listening_attempt_id",
    "reading": "reading_attempt_id",
    "writing": "writing_attempt_id",
    "speaking": "speaking_attempt_id",
}


class AttemptNotFoundError(LookupError):
    pass


class MockNotFoundError(LookupError):
    pass


class AttemptStateError(RuntimeError):
    """The requested transition is not allowed from the attempt's current state."""


@dataclass(frozen=True)
class Attempt:
    id: str
    module: str
    prompt_id: str
    prompt_text: str
    status: str  # created | in_progress | submitted | grading | graded | ungraded
    created_at: float
    started_at: float | None
    deadline_at: float | None
    submitted_at: float | None
    late: bool
    draft_text: str
    draft_saved_at: float | None
    final_text: str | None
    report_json: str | None
    error: str | None
    retryable: bool
    graded_at: float | None
    sample: bool = False  # a quick sample test: short clock, never a real mock score

    @property
    def essay(self) -> str:
        return self.final_text if self.final_text is not None else self.draft_text


@dataclass(frozen=True)
class Mock:
    id: str
    created_at: float
    attempt_ids: dict[str, str | None]  # module key ("listening", ...) -> attempt id
    sample: bool = False


def _mock_row(r: sqlite3.Row) -> Mock:
    return Mock(
        id=r["id"], created_at=r["created_at"],
        attempt_ids={key: r[col] for key, col in MOCK_ATTEMPT_COLUMNS.items()},
        sample=bool(r["sample"]),
    )


def _row(r: sqlite3.Row) -> Attempt:
    return Attempt(
        id=r["id"], module=r["module"], prompt_id=r["prompt_id"], prompt_text=r["prompt_text"],
        status=r["status"], created_at=r["created_at"], started_at=r["started_at"],
        deadline_at=r["deadline_at"], submitted_at=r["submitted_at"], late=bool(r["late"]),
        draft_text=r["draft_text"], draft_saved_at=r["draft_saved_at"],
        final_text=r["final_text"], report_json=r["report_json"], error=r["error"],
        retryable=bool(r["retryable"]), graded_at=r["graded_at"], sample=bool(r["sample"]),
    )


class AttemptStore:
    def __init__(self, path: Path, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self.clock = clock
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute(_SCHEMA)
            db.execute(_MOCK_SCHEMA)
            # A database made before a module existed has no column for its link.
            have = {row["name"] for row in db.execute("PRAGMA table_info(mocks)")}
            for column in MOCK_ATTEMPT_COLUMNS.values():
                if column not in have:
                    db.execute(f"ALTER TABLE mocks ADD COLUMN {column} TEXT")
            for table in ("mocks", "attempts"):
                cols = {row["name"] for row in db.execute(f"PRAGMA table_info({table})")}
                if "sample" not in cols:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN sample INTEGER NOT NULL DEFAULT 0")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self._path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with self._lock:
                yield db
                db.commit()
        finally:
            db.close()

    @staticmethod
    def _fetch(db: sqlite3.Connection, attempt_id: str) -> Attempt:
        row = db.execute("SELECT * FROM attempts WHERE id = ?", (attempt_id,)).fetchone()
        if row is None:
            raise AttemptNotFoundError(attempt_id)
        return _row(row)

    def get(self, attempt_id: str) -> Attempt:
        with self._connect() as db:
            return self._fetch(db, attempt_id)

    def recent(self, limit: int = 20, module: str = MODULE_WRITING_T2) -> list[Attempt]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM attempts WHERE module = ? AND status != 'created' AND sample = 0 "
                "ORDER BY COALESCE(started_at, created_at) DESC LIMIT ?",
                (module, limit),
            ).fetchall()
        return [_row(r) for r in rows]

    def create(
        self, prompt_id: str, prompt_text: str, module: str = MODULE_WRITING_T2,
        sample: bool = False,
    ) -> Attempt:
        attempt_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO attempts (id, module, prompt_id, prompt_text, status, created_at, "
                "sample) VALUES (?, ?, ?, ?, 'created', ?, ?)",
                (attempt_id, module, prompt_id, prompt_text, self.clock(), int(sample)),
            )
        return self.get(attempt_id)

    def start(self, attempt_id: str) -> Attempt:
        """Start the clock. Idempotent: a second call returns the running attempt unchanged."""
        attempt = self.get(attempt_id)
        if attempt.status != "created":
            return attempt
        now = self.clock()
        allowed_s = allowed_s_for(attempt.module, attempt.sample)
        with self._connect() as db:
            db.execute(
                "UPDATE attempts SET status = 'in_progress', started_at = ?, deadline_at = ? "
                "WHERE id = ? AND status = 'created'",
                (now, now + allowed_s, attempt_id),
            )
        return self.get(attempt_id)

    def save_draft(self, attempt_id: str, text: str) -> Attempt:
        attempt = self.get(attempt_id)
        now = self.clock()
        if attempt.status != "in_progress":
            raise AttemptStateError(f"attempt is {attempt.status}, not in progress")
        assert attempt.deadline_at is not None
        if now > attempt.deadline_at + GRACE_S:
            raise AttemptStateError("time is up; submit the attempt")
        with self._connect() as db:
            db.execute(
                "UPDATE attempts SET draft_text = ?, draft_saved_at = ? WHERE id = ?",
                (text, now, attempt_id),
            )
        return self.get(attempt_id)

    def submit(self, attempt_id: str, text: str) -> tuple[Attempt, bool]:
        """
        Final text; idempotent once submitted. Past deadline + grace it is marked late and the
        text is the last autosave, so nothing written after time was up is marked.

        Returns the attempt and whether this call made the in_progress -> submitted transition.
        Of several simultaneous submits exactly one gets True, so only that caller starts marking.
        """
        with self._connect() as db:
            attempt = self._fetch(db, attempt_id)
            if attempt.status != "in_progress":
                if attempt.final_text is not None:
                    return attempt, False
                raise AttemptStateError(f"attempt is {attempt.status}, not in progress")
            assert attempt.deadline_at is not None
            now = self.clock()
            late = now > attempt.deadline_at + GRACE_S
            if late:
                text = attempt.draft_text
            moved = db.execute(
                "UPDATE attempts SET status = 'submitted', final_text = ?, draft_text = ?, "
                "submitted_at = ?, late = ? WHERE id = ? AND status = 'in_progress'",
                (text, text, now, int(late), attempt_id),
            ).rowcount == 1
            return self._fetch(db, attempt_id), moved

    def begin_grading(self, attempt_id: str) -> tuple[Attempt, bool]:
        """
        submitted -> grading; also re-opens an ungraded attempt whose failure was retryable.
        Returns the attempt and whether this call made the transition: an attempt that is already
        grading is left alone (False), so a second caller never starts a second marking.
        """
        with self._connect() as db:
            attempt = self._fetch(db, attempt_id)
            if attempt.status == "grading":
                return attempt, False
            moved = db.execute(
                "UPDATE attempts SET status = 'grading', error = NULL, retryable = 0 "
                "WHERE id = ? AND "
                "(status = 'submitted' OR (status = 'ungraded' AND retryable = 1))",
                (attempt_id,),
            ).rowcount == 1
            if not moved:
                raise AttemptStateError(f"attempt is {attempt.status}, cannot be marked")
            return self._fetch(db, attempt_id), True

    def fail_interrupted(self, error: str) -> int:
        """
        Restart recovery: marking runs in-process, so an attempt still 'grading' (or 'submitted'
        but never picked up) when the server starts lost its worker. The essay is kept and the
        failure is retryable. Returns how many attempts were settled.
        """
        with self._connect() as db:
            return db.execute(
                "UPDATE attempts SET status = 'ungraded', error = ?, retryable = 1 "
                "WHERE status IN ('submitted', 'grading')",
                (error,),
            ).rowcount

    def finish(self, attempt_id: str, report_json: str, graded: bool) -> Attempt:
        with self._connect() as db:
            db.execute(
                "UPDATE attempts SET status = ?, report_json = ?, graded_at = ?, error = NULL, "
                "retryable = 0 WHERE id = ?",
                ("graded" if graded else "ungraded", report_json, self.clock(), attempt_id),
            )
        return self.get(attempt_id)

    def fail(self, attempt_id: str, error: str, retryable: bool = True) -> Attempt:
        with self._connect() as db:
            db.execute(
                "UPDATE attempts SET status = 'ungraded', error = ?, retryable = ? WHERE id = ?",
                (error, int(retryable), attempt_id),
            )
        return self.get(attempt_id)

    def previous_graded(self, attempt: Attempt) -> Attempt | None:
        with self._connect() as db:
            row = db.execute(
                "SELECT * FROM attempts WHERE module = ? AND status = 'graded' AND id != ? "
                "AND sample = ? AND submitted_at < ? ORDER BY submitted_at DESC LIMIT 1",
                (
                    attempt.module, attempt.id, int(attempt.sample),
                    attempt.submitted_at or self.clock(),
                ),
            ).fetchone()
        return _row(row) if row else None

    def create_mock(self, sample: bool = False) -> Mock:
        mock_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute(
                "INSERT INTO mocks (id, created_at, sample) VALUES (?, ?, ?)",
                (mock_id, self.clock(), int(sample)),
            )
        return self.get_mock(mock_id)

    def get_mock(self, mock_id: str) -> Mock:
        with self._connect() as db:
            row = db.execute("SELECT * FROM mocks WHERE id = ?", (mock_id,)).fetchone()
        if row is None:
            raise MockNotFoundError(mock_id)
        return _mock_row(row)

    def recent_mocks(self, limit: int = 20) -> list[Mock]:
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM mocks WHERE sample = 0 ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [_mock_row(r) for r in rows]

    def link_mock_attempt(self, mock_id: str, key: str, attempt_id: str) -> Mock:
        """Record a module's attempt on the mock; a module that already has one keeps it."""
        column = MOCK_ATTEMPT_COLUMNS[key]  # a KeyError here is a bug, not user input
        with self._connect() as db:
            db.execute(
                f"UPDATE mocks SET {column} = ? WHERE id = ? AND {column} IS NULL",
                (attempt_id, mock_id),
            )
        return self.get_mock(mock_id)
