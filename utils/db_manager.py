SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS jobs (
    job_id              TEXT PRIMARY KEY,
    video_id            TEXT NOT NULL,
    timestamp           REAL NOT NULL,
    action_id           INTEGER NOT NULL,
    start_sec           REAL,
    end_sec             REAL,
    bbox_x1             REAL,
    bbox_y1             REAL,
    bbox_x2             REAL,
    bbox_y2             REAL,
    is_primary          INTEGER DEFAULT 1,   -- 1=primary, 0=reserve
    replaced_job_id     TEXT,                -- if this replaced another
    status              TEXT DEFAULT 'pending',
    source              TEXT,                -- youtube|s3|wayback|full_yt
    trimmable           INTEGER,             -- 1=yes 0=no NULL=unchecked
    attempts            INTEGER DEFAULT 0,
    last_attempt        TEXT,
    error_msg           TEXT,
    quality_score       REAL,
    clip_size_mb        REAL,
    npz_path            TEXT,
    created_at          TEXT DEFAULT (datetime('now')),
    updated_at          TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS dead_videos (
    video_id            TEXT PRIMARY KEY,
    reason              TEXT,
    is_non_trimmable    INTEGER DEFAULT 0,   -- flag non-trimmable
    discovered_at       TEXT DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS class_counts (
    action_id           INTEGER PRIMARY KEY,
    success_count       INTEGER DEFAULT 0,
    target_count        INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_runs (
    run_id              TEXT PRIMARY KEY,
    download_mode       TEXT,
    started_at          TEXT,
    finished_at         TEXT,
    config_snapshot     TEXT,
    final_stats         TEXT
);

CREATE TABLE IF NOT EXISTS trimmability_cache (
    video_id            TEXT PRIMARY KEY,
    is_trimmable        INTEGER NOT NULL,    -- 1=DASH 0=progressive
    format_note         TEXT,
    checked_at          TEXT DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_jobs_status    ON jobs(status);
CREATE INDEX IF NOT EXISTS idx_jobs_action_id ON jobs(action_id);
CREATE INDEX IF NOT EXISTS idx_jobs_video_id  ON jobs(video_id);
CREATE INDEX IF NOT EXISTS idx_jobs_primary   ON jobs(is_primary);

CREATE TABLE IF NOT EXISTS downloads (
    video_id    TEXT NOT NULL,
    dataset     TEXT NOT NULL,
    status      TEXT DEFAULT 'pending',
    source      TEXT,
    attempts    INTEGER DEFAULT 0,
    file_path   TEXT,
    duration_s  REAL,
    last_error  TEXT,
    updated_at  TEXT,
    PRIMARY KEY (video_id, dataset)
);
CREATE TABLE IF NOT EXISTS annotations (
    video_id      TEXT NOT NULL,
    dataset       TEXT NOT NULL,
    timestamp_s   REAL NOT NULL,
    person_id     TEXT NOT NULL,
    status        TEXT DEFAULT 'pending',
    output_path   TEXT,
    quality_score REAL,
    last_error    TEXT,
    updated_at    TEXT,
    PRIMARY KEY (video_id, dataset, timestamp_s, person_id)
);
"""

import sqlite3
import threading
import json
from datetime import datetime
from typing import Optional
from pathlib import Path

class DBManager:
    def __init__(self, db_path: str):
        self.db_path  = db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._local   = threading.local()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        if not hasattr(self._local, "conn"):
            self._local.conn = sqlite3.connect(
                self.db_path, timeout=30,
                check_same_thread=False
            )
            self._local.conn.row_factory = sqlite3.Row
            self._local.conn.executescript(
                "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;"
            )
        return self._local.conn

    def _init_db(self):
        conn = sqlite3.connect(self.db_path)
        conn.executescript(SCHEMA)
        conn.commit()
        conn.close()

    # ── Jobs ────────────────────────────────────────────────────

    def insert_jobs(self, jobs: list):
        self._conn().executemany("""
            INSERT OR IGNORE INTO jobs
            (job_id, video_id, timestamp, action_id,
             start_sec, end_sec, bbox_x1, bbox_y1,
             bbox_x2, bbox_y2, is_primary)
            VALUES
            (:job_id,:video_id,:timestamp,:action_id,
             :start_sec,:end_sec,:bbox_x1,:bbox_y1,
             :bbox_x2,:bbox_y2,:is_primary)
        """, jobs)
        self._conn().commit()

    def update_job_status(self, job_id: str, status: str, **kwargs):
        kwargs.update({
            "status":     status,
            "updated_at": datetime.now().isoformat(),
            "job_id":     job_id
        })
        sets = ", ".join(
            f"{k}=:{k}" for k in kwargs if k != "job_id"
        )
        self._conn().execute(
            f"UPDATE jobs SET {sets} WHERE job_id=:job_id", kwargs
        )
        self._conn().commit()

    def get_pending_jobs(self, action_ids: list,
                         include_reserves: bool = True) -> list:
        ph   = ",".join("?" * len(action_ids))
        prim = "" if include_reserves else "AND is_primary=1"
        rows = self._conn().execute(f"""
            SELECT * FROM jobs
            WHERE status IN ('pending','failed_temp')
            AND   action_id IN ({ph})
            AND   video_id NOT IN (SELECT video_id FROM dead_videos)
            {prim}
            ORDER BY is_primary DESC, action_id, rowid
        """, action_ids).fetchall()
        return [dict(r) for r in rows]

    def get_completed_job_ids(self) -> set:
        rows = self._conn().execute(
            "SELECT job_id FROM jobs WHERE status='done'"
        ).fetchall()
        return {r[0] for r in rows}

    # ── Dead videos ─────────────────────────────────────────────

    def mark_video_dead(self, video_id: str, reason: str,
                        is_non_trimmable: bool = False):
        conn = self._conn()
        conn.execute("""
            INSERT OR REPLACE INTO dead_videos
            (video_id, reason, is_non_trimmable)
            VALUES (?,?,?)
        """, (video_id, reason, int(is_non_trimmable)))
        conn.execute("""
            UPDATE jobs SET status='failed_perm', error_msg=?
            WHERE video_id=? AND status NOT IN ('done','skipped')
        """, (reason, video_id))
        conn.commit()

    def is_video_dead(self, video_id: str) -> bool:
        r = self._conn().execute(
            "SELECT 1 FROM dead_videos WHERE video_id=?",
            (video_id,)
        ).fetchone()
        return r is not None

    # ── Trimmability cache ───────────────────────────────────────

    def get_trimmability(self, video_id: str) -> Optional[bool]:
        r = self._conn().execute("""
            SELECT is_trimmable FROM trimmability_cache
            WHERE video_id=?
        """, (video_id,)).fetchone()
        return bool(r[0]) if r else None

    def set_trimmability(self, video_id: str,
                         is_trimmable: bool, fmt: str = ""):
        self._conn().execute("""
            INSERT OR REPLACE INTO trimmability_cache
            (video_id, is_trimmable, format_note)
            VALUES (?,?,?)
        """, (video_id, int(is_trimmable), fmt))
        self._conn().commit()

    # ── Class caps ──────────────────────────────────────────────

    def init_class_targets(self, targets: dict):
        conn = self._conn()
        for action_id, target in targets.items():
            conn.execute("""
                INSERT OR IGNORE INTO class_counts
                (action_id, target_count) VALUES (?,?)
            """, (action_id, target))
        conn.commit()

    def increment_class_count(self, action_id: int) -> int:
        conn = self._conn()
        conn.execute("""
            UPDATE class_counts
            SET success_count = success_count + 1
            WHERE action_id=?
        """, (action_id,))
        conn.commit()
        return conn.execute(
            "SELECT success_count FROM class_counts WHERE action_id=?",
            (action_id,)
        ).fetchone()[0]

    def is_class_full(self, action_id: int) -> bool:
        r = self._conn().execute("""
            SELECT success_count >= target_count
            FROM class_counts WHERE action_id=?
        """, (action_id,)).fetchone()
        return bool(r[0]) if r else False

    def get_class_stats(self) -> dict:
        rows = self._conn().execute(
            "SELECT action_id, success_count, target_count "
            "FROM class_counts"
        ).fetchall()
        return {r[0]: {"done": r[1], "target": r[2]} for r in rows}
    
    # Existing methods for backwards compability...
    def is_downloaded(self, video_id: str, dataset: str) -> bool:
        c = self._conn()
        row = c.execute("SELECT status FROM downloads WHERE video_id=? AND dataset=?",
                  (video_id, dataset)).fetchone()
        return bool(row and row["status"] == "done")

    def get_pending_downloads(self, dataset: str) -> list:
        # placeholder
        return []
        
    def get_failed_downloads(self, dataset: str) -> list:
        # placeholder
        return []

    def mark_download_start(self, video_id: str, dataset: str):
        existing = self._conn().execute(
            "SELECT attempts FROM downloads WHERE video_id=? AND dataset=?",
            (video_id, dataset)
        ).fetchone()
        attempts = (existing[0] + 1) if existing else 1
        self._conn().execute("""
            INSERT OR REPLACE INTO downloads
            (video_id, dataset, status, attempts, updated_at)
            VALUES (?, ?, 'started', ?, ?)
        """, (video_id, dataset, attempts, datetime.now().isoformat()))
        self._conn().commit()

    def mark_download_done(self, video_id: str, dataset: str, source: str,
                          file_path: str = None, duration_s: float = None):
        self._conn().execute("""
            INSERT OR REPLACE INTO downloads
            (video_id, dataset, status, source, file_path, duration_s, last_error, updated_at)
            VALUES (?, ?, 'done', ?, ?, ?, NULL, ?)
        """, (video_id, dataset, source, file_path, duration_s, datetime.now().isoformat()))
        self._conn().commit()

    def mark_download_failed(self, video_id: str, dataset: str, error: str):
        self._conn().execute("""
            INSERT OR REPLACE INTO downloads
            (video_id, dataset, status, last_error, updated_at)
            VALUES (?, ?, 'failed', ?, ?)
        """, (video_id, dataset, error, datetime.now().isoformat()))
        self._conn().commit()

    # ── Annotations ─────────────────────────────────────────────────

    def get_stale_annotations(self, dataset: str, max_age_minutes: int = 60) -> list:
        import time
        from datetime import datetime, timedelta
        cutoff = datetime.now() - timedelta(minutes=max_age_minutes)
        rows = self._conn().execute("""
            SELECT video_id, timestamp_s, person_id
            FROM annotations
            WHERE dataset=? AND status='annotating'
            AND updated_at < ?
        """, (dataset, cutoff.isoformat())).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

    def reset_annotation_to_pending(self, video_id: str, timestamp_s: float,
                                    person_id: str, dataset: str):
        self._conn().execute("""
            UPDATE annotations
            SET status='pending', last_error=NULL, updated_at=?
            WHERE video_id=? AND timestamp_s=? AND person_id=? AND dataset=?
        """, (datetime.now().isoformat(), video_id, timestamp_s, person_id, dataset))
        self._conn().commit()

    def get_done_annotation_entries(self, dataset: str) -> list:
        rows = self._conn().execute("""
            SELECT video_id, timestamp_s, person_id, output_path
            FROM annotations
            WHERE dataset=? AND status='done' AND output_path IS NOT NULL
        """, (dataset,)).fetchall()
        return [(r[0], r[1], r[2], r[3]) for r in rows]

    def register_annotation(self, video_id: str, dataset: str,
                           timestamp_s: float, person_id: str,
                           status: str = 'pending', output_path: str = None):
        self._conn().execute("""
            INSERT OR REPLACE INTO annotations
            (video_id, dataset, timestamp_s, person_id, status, output_path, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (video_id, dataset, timestamp_s, person_id, status, output_path,
              datetime.now().isoformat()))
        self._conn().commit()

    def mark_annotation_done(self, video_id: str, dataset: str,
                             timestamp_s: float, person_id: str,
                             output_path: str, quality_score: float = None):
        self._conn().execute("""
            UPDATE annotations
            SET status='done', output_path=?, quality_score=?, updated_at=?
            WHERE video_id=? AND timestamp_s=? AND person_id=? AND dataset=?
        """, (output_path, quality_score, datetime.now().isoformat(),
              video_id, timestamp_s, person_id, dataset))
        self._conn().commit()

    def mark_annotation_failed(self, video_id: str, dataset: str,
                              timestamp_s: float, person_id: str,
                              error: str):
        self._conn().execute("""
            UPDATE annotations
            SET status='failed', last_error=?, updated_at=?
            WHERE video_id=? AND timestamp_s=? AND person_id=? AND dataset=?
        """, (error, datetime.now().isoformat(),
              video_id, timestamp_s, person_id, dataset))
        self._conn().commit()

    def get_pending_annotations(self, dataset: str) -> list:
        rows = self._conn().execute("""
            SELECT video_id, timestamp_s, person_id
            FROM annotations
            WHERE dataset=? AND status='pending'
        """, (dataset,)).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

    def get_annotation_status_counts(self, dataset: str) -> dict:
        rows = self._conn().execute("""
            SELECT status, COUNT(*) FROM annotations
            WHERE dataset=? GROUP BY status
        """, (dataset,)).fetchall()
        return {r[0]: r[1] for r in rows}

    def annotation_summary(self, dataset: str) -> str:
        counts = self.get_annotation_status_counts(dataset)
        total = sum(counts.values())
        done = counts.get('done', 0)
        pending = counts.get('pending', 0)
        failed = counts.get('failed', 0)
        return f"total={total} done={done} pending={pending} failed={failed}"
