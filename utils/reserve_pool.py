import threading
from collections import defaultdict

class ReservePool:
    def __init__(self, reserve_jobs: list, db):
        self.db     = db
        self._lock  = threading.Lock()

        self._pool  = defaultdict(list)
        for job in reserve_jobs:
            self._pool[job["action_id"]].append(job)

        self._index = defaultdict(int)

        print(f"[ReservePool] Initialized:")
        for cid, jobs in self._pool.items():
            print(f"  Class {cid}: {len(jobs)} reserve jobs")

    def pull(self, action_id: int) -> dict | None:
        with self._lock:
            pool = self._pool[action_id]
            idx  = self._index[action_id]

            while idx < len(pool):
                job = pool[idx]
                idx += 1

                if self.db.is_video_dead(job["video_id"]):
                    continue

                if self._is_done(job["job_id"]):
                    continue

                self._index[action_id] = idx
                return job

            self._index[action_id] = idx
            return None

    def remaining(self, action_id: int) -> int:
        with self._lock:
            total = len(self._pool[action_id])
            used  = self._index[action_id]
            return max(0, total - used)

    def _is_done(self, job_id: str) -> bool:
        r = self.db._conn().execute(
            "SELECT 1 FROM jobs WHERE job_id=? AND status='done'",
            (job_id,)
        ).fetchone()
        return r is not None
