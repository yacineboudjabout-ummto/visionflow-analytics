"""SQLite event store: a queue-fed writer thread plus short-lived read connections (WAL mode)."""

from __future__ import annotations

import csv
import io
import json
import logging
import queue
import sqlite3
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from visionflow.config import StorageConfig
from visionflow.types import AlertEvent, CrossingEvent, ZoneTransition

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS crossings (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, ts REAL NOT NULL,
    line_id TEXT NOT NULL, line_name TEXT NOT NULL, track_id INTEGER NOT NULL, class TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('IN', 'OUT')),
    x REAL NOT NULL, y REAL NOT NULL, speed_px_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS zone_dwells (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, ts REAL NOT NULL,
    zone_id TEXT NOT NULL, zone_name TEXT NOT NULL, track_id INTEGER NOT NULL, class TEXT NOT NULL,
    dwell_s REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, ts REAL NOT NULL,
    rule TEXT NOT NULL, zone_id TEXT NOT NULL, zone_name TEXT NOT NULL, track_id INTEGER,
    value REAL NOT NULL, threshold REAL NOT NULL, message TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, ts REAL NOT NULL,
    fps REAL NOT NULL, latency_p95_ms REAL NOT NULL, cpu_percent REAL NOT NULL, ram_mb REAL NOT NULL,
    active_tracks INTEGER NOT NULL, frames_dropped INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_crossings_ts ON crossings (ts);
CREATE INDEX IF NOT EXISTS idx_zone_dwells_ts ON zone_dwells (ts);
CREATE INDEX IF NOT EXISTS idx_alerts_ts ON alerts (ts);
CREATE INDEX IF NOT EXISTS idx_telemetry_ts ON telemetry (ts);
"""

_INSERTS = {
    "crossings": "INSERT INTO crossings (session, ts, line_id, line_name, track_id, class, direction, x, y,"
    " speed_px_s) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
    "zone_dwells": "INSERT INTO zone_dwells (session, ts, zone_id, zone_name, track_id, class, dwell_s)"
    " VALUES (?, ?, ?, ?, ?, ?, ?)",
    "alerts": "INSERT INTO alerts (session, ts, rule, zone_id, zone_name, track_id, value, threshold,"
    " message) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
    "telemetry": "INSERT INTO telemetry (session, ts, fps, latency_p95_ms, cpu_percent, ram_mb,"
    " active_tracks, frames_dropped) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
}

# Every event kind mapped onto one flat shape, for the feed and the CSV export.
_EVENTS = """
SELECT ts, session, 'crossing' AS type, line_id AS source_id, line_name AS source_name, track_id,
       class, direction, NULL AS dwell_s, speed_px_s, NULL AS value, NULL AS threshold,
       class || ' #' || track_id || ' crossed ' || line_name || ' (' || direction || ')' AS message
  FROM crossings
UNION ALL
SELECT ts, session, 'dwell', zone_id, zone_name, track_id, class, NULL, dwell_s, NULL, NULL, NULL,
       class || ' #' || track_id || ' left ' || zone_name || ' after ' || printf('%.1f', dwell_s) || ' s'
  FROM zone_dwells
UNION ALL
SELECT ts, session, 'alert', zone_id, zone_name, track_id, NULL, NULL, NULL, NULL, value, threshold, message
  FROM alerts
"""
EVENT_COLUMNS = [
    "time",
    "ts",
    "session",
    "type",
    "source_id",
    "source_name",
    "track_id",
    "class",
    "direction",
    "dwell_s",
    "speed_px_s",
    "value",
    "threshold",
    "message",
]
_Row = tuple[str, tuple[Any, ...]]


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(timespec="milliseconds")


class AnalyticsStore:
    """Producers only enqueue; all writes happen in batched transactions on the writer thread."""

    def __init__(self, config: StorageConfig, session: str | None = None) -> None:
        self._config = config
        self._path = Path(config.path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self.session = session or uuid.uuid4().hex[:12]
        self._queue: queue.Queue[_Row | threading.Event | None] = queue.Queue(maxsize=50_000)
        self.rows_lost = 0
        with closing(self._connect()) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.executescript(_SCHEMA)
            cutoff = time.time() - config.retention_days * 86_400
            for table in _INSERTS:
                conn.execute(f"DELETE FROM {table} WHERE ts < ?", (cutoff,))
        self._thread = threading.Thread(target=self._run, name="db-writer", daemon=True)
        self._thread.start()

    # -- producers (any thread, never block) -----------------------------------------------

    def add_crossing(self, e: CrossingEvent) -> None:
        self._put(
            "crossings",
            e.wall_time, e.line_id, e.line_name, e.track_id, e.class_name, e.direction, *e.position,
            e.speed_px_s,
        )  # fmt: skip

    def add_dwell(self, e: ZoneTransition) -> None:
        if e.dwell_s is not None:
            self._put("zone_dwells", e.wall_time, e.zone_id, e.zone_name, e.track_id, e.class_name, e.dwell_s)

    def add_alert(self, e: AlertEvent) -> None:
        self._put(
            "alerts",
            e.wall_time, e.rule, e.zone_id, e.zone_name, e.track_id, e.value, e.threshold, e.message,
        )  # fmt: skip

    def add_telemetry(
        self, fps: float, latency_p95_ms: float, cpu: float, ram_mb: float, tracks: int, dropped: int
    ) -> None:
        self._put("telemetry", time.time(), fps, latency_p95_ms, cpu, ram_mb, tracks, dropped)

    def _put(self, table: str, *values: Any) -> None:
        try:
            self._queue.put_nowait((table, (self.session, *values)))
        except queue.Full:  # disk stalled for a long time: losing rows beats losing the video
            self.rows_lost += 1

    # -- lifecycle -------------------------------------------------------------------------

    def flush(self, timeout: float = 5.0) -> bool:
        """Block until everything queued so far is committed."""
        if not self._thread.is_alive():
            return True
        done = threading.Event()
        self._queue.put(done)
        return done.wait(timeout)

    def close(self) -> None:
        if self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(10.0)

    # -- readers ---------------------------------------------------------------------------

    def events(self, limit: int = 100, event_type: str | None = None) -> list[dict[str, Any]]:
        """Most recent events first."""
        query, params = f"SELECT * FROM ({_EVENTS})", []
        if event_type:
            query += " WHERE type = ?"
            params.append(event_type)
        query += " ORDER BY ts DESC LIMIT ?"
        with closing(self._connect()) as conn:
            rows = conn.execute(query, (*params, limit)).fetchall()
        return [{"time": _iso(row["ts"]), **dict(row)} for row in rows]

    def export_csv(self) -> Iterator[str]:
        """Stream every event, oldest first, without loading the table into memory."""
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=EVENT_COLUMNS)
        writer.writeheader()
        for row in self._iterate(f"SELECT * FROM ({_EVENTS}) ORDER BY ts"):
            writer.writerow({"time": _iso(row["ts"]), **{k: _csv_safe(row[k]) for k in row.keys()}})  # noqa: SIM118
            if buffer.tell() > 64_000:
                yield buffer.getvalue()
                buffer.seek(0)
                buffer.truncate()
        yield buffer.getvalue()

    def export_json(self, summary: dict[str, Any]) -> Iterator[str]:
        """Stream a full report: the live summary plus every table."""
        head = {"generated_at": _iso(time.time()), "session": self.session, "summary": summary}
        yield json.dumps(head)[:-1]
        for table in _INSERTS:
            yield f', "{table}": ['
            for i, row in enumerate(self._iterate(f"SELECT * FROM {table} ORDER BY ts")):
                yield (", " if i else "") + json.dumps({"time": _iso(row["ts"]), **dict(row)})
            yield "]"
        yield "}"

    # -- internals -------------------------------------------------------------------------

    def _connect(self) -> sqlite3.Connection:
        # check_same_thread: export generators are resumed on different thread-pool threads, one at a time.
        conn = sqlite3.connect(self._path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _iterate(self, query: str) -> Iterator[sqlite3.Row]:
        with closing(self._connect()) as conn:
            yield from conn.execute(query)

    def _run(self) -> None:
        with closing(self._connect()) as conn:
            running = True
            while running:
                batch: dict[str, list[tuple[Any, ...]]] = {}
                waiters: list[threading.Event] = []
                size = 0
                deadline = time.monotonic() + self._config.flush_interval_s
                while size < self._config.batch_size:
                    try:
                        item = self._queue.get(timeout=max(deadline - time.monotonic(), 0.0))
                    except queue.Empty:
                        break
                    if item is None:
                        running = False
                        break
                    if isinstance(item, threading.Event):
                        waiters.append(item)
                        break
                    batch.setdefault(item[0], []).append(item[1])
                    size += 1
                if size:
                    self._write(conn, batch, size)
                for waiter in waiters:
                    waiter.set()

    def _write(self, conn: sqlite3.Connection, batch: dict[str, list[tuple[Any, ...]]], size: int) -> None:
        try:
            with conn:
                for table, rows in batch.items():
                    conn.executemany(_INSERTS[table], rows)
        except sqlite3.Error:
            self.rows_lost += size
            logger.exception("Could not write %d analytics rows", size)


def _csv_safe(value: Any) -> Any:
    """Stop spreadsheets from evaluating user-chosen names such as ``=cmd()`` as formulas."""
    return f"'{value}" if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r") else value
