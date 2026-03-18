import os
import threading
import queue
import signal
import time
import itertools
from concurrent.futures import ThreadPoolExecutor

from scripts.build_download_queue  import build_download_queue
from scripts.extract_and_discard   import SkeletonExtractor
from downloaders.download_mode_router import DownloadModeRouter
from utils.class_limiter           import ClassLimiter
from utils.reserve_pool            import ReservePool
from utils.pipeline_monitor        import PipelineMonitor

_POISON_PILL = object()

class StreamPipeline:

    def __init__(self, config: dict, db):
        self.config = config
        self.db     = db

        # Core components
        self.router    = DownloadModeRouter(
            config, db, config["temp_clip_dir"]
        )
        self.extractor = SkeletonExtractor(
            config, db, config["npz_output_dir"]
        )
        
        # Build mapping for limiter display
        names_map = {}
        if "target_class_ids" in config and "target_class_names" in config:
            names_map = dict(zip(config["target_class_ids"], config["target_class_names"]))

        self.limiter   = ClassLimiter(
            db,
            {cid: config["max_per_class"]
             for cid in config["target_class_ids"]},
            names_map=names_map
        )

        self.ann_queue = queue.Queue(
            maxsize=config.get("annotation_queue_maxsize", 8)
        )

        self._stats = {
            "downloaded":    0,
            "annotated":     0,
            "replaced":      0,
            "non_trimmable": 0,
            "dead":          0,
            "failed_ann":    0,
            "skipped":       0,
        }
        self._stats_lock = threading.Lock()
        self._shutdown   = threading.Event()

        self.reserve_pool = None

        signal.signal(signal.SIGTERM, self._sigterm)
        signal.signal(signal.SIGINT,  self._sigterm)

    def run(self):
        print(f"\n{'='*60}")
        print(f"  STREAM PIPELINE — Mode: {self.config.get('download_mode', 'hybrid_safe')}")
        print(f"{'='*60}\n")
        
        os.makedirs(self.config["temp_clip_dir"], exist_ok=True)

        primary_jobs, reserve_jobs = build_download_queue(
            csv_path           = self.config["csv_train"],
            target_class_ids   = self.config["target_class_ids"],
            max_per_class      = self.config["max_per_class"],
            reserve_multiplier = self.config.get("reserve_multiplier", 3),
        )

        for job in primary_jobs:
            job["is_primary"] = 1
        for job in reserve_jobs:
            job["is_primary"] = 0

        self.db.insert_jobs(primary_jobs + reserve_jobs)
        self.db.init_class_targets({
            cid: self.config["max_per_class"]
            for cid in self.config["target_class_ids"]
        })

        self.reserve_pool = ReservePool(reserve_jobs, self.db)

        done_ids = self.db.get_completed_job_ids()
        pending  = [j for j in primary_jobs
                    if j["job_id"] not in done_ids]

        print(f"Primary jobs:  {len(primary_jobs)}")
        print(f"Reserve pool:  {len(reserve_jobs)}")
        print(f"Already done:  {len(done_ids)}")
        print(f"To process:    {len(pending)}\n")

        if not pending and self.limiter.all_classes_full():
            print("All classes already at target. Nothing to do.")
            return

        n_ann = self.config.get("annotate_workers", 2)
        n_dl  = self.config.get("download_workers", 4)

        ann_threads = [
            threading.Thread(
                target = self._annotation_worker,
                name   = f"Ann-{i}",
                daemon = True
            )
            for i in range(n_ann)
        ]
        for t in ann_threads:
            t.start()

        monitor = threading.Thread(
            target=self._monitor_loop, daemon=True, name="Monitor"
        )
        monitor.start()

        all_jobs_to_process = list(pending)

        with ThreadPoolExecutor(
            max_workers     = n_dl,
            thread_name_prefix = "DL"
        ) as pool:
            pool.map(self._download_worker, all_jobs_to_process)

        print("\nAll downloads complete. Draining annotation queue...")
        for _ in range(n_ann):
            self.ann_queue.put(_POISON_PILL)
        for t in ann_threads:
            t.join()

        self._shutdown.set()
        monitor.join(timeout=3)
        self._print_final()

    def _download_worker(self, job: dict):
        if self._shutdown.is_set():
            return

        action_id = job["action_id"]
        video_id  = job["video_id"]

        if self.limiter.is_full(action_id):
            self.db.update_job_status(job["job_id"], "skipped")
            with self._stats_lock:
                self._stats["skipped"] += 1
            return

        if self.db.is_video_dead(video_id):
            self._handle_failed_job(job, "dead")
            return

        self.db.update_job_status(
            job["job_id"], "downloading",
            attempts=job.get("attempts", 0) + 1
        )

        clip_path, source, outcome = self.router.download(job)

        if outcome == "success" and clip_path:
            self.db.update_job_status(
                job["job_id"], "downloaded", source=source
            )
            with self._stats_lock:
                self._stats["downloaded"] += 1

            self.ann_queue.put((job, clip_path))

        elif outcome == "replace":
            with self._stats_lock:
                if source == "non_trimmable":
                    self._stats["non_trimmable"] += 1
                else:
                    self._stats["dead"] += 1

            self._handle_failed_job(job, outcome)

    def _handle_failed_job(self, job: dict, reason: str):
        action_id = job["action_id"]

        if self.limiter.is_full(action_id):
            return

        replacement = self.reserve_pool.pull(action_id)

        if replacement is None:
            remaining = self.reserve_pool.remaining(action_id)
            print(f"[WARN] Reserve pool exhausted for class "
                  f"{action_id} (remaining={remaining})")
            return

        with self._stats_lock:
            self._stats["replaced"] += 1

        print(f"[REPLACE] {job['video_id']} ({reason}) "
              f"→ {replacement['video_id']}")

        self._download_worker(replacement)

    def _annotation_worker(self):
        name = threading.current_thread().name
        print(f"[{name}] Ready")

        while not self._shutdown.is_set():
            try:
                item = self.ann_queue.get(timeout=5)
            except queue.Empty:
                continue

            if item is _POISON_PILL:
                self.ann_queue.task_done()
                break

            job, clip_path = item
            action_id      = job["action_id"]

            if self.limiter.is_full(action_id):
                if os.path.exists(clip_path):
                    os.remove(clip_path)
                self.db.update_job_status(job["job_id"], "skipped")
                self.ann_queue.task_done()
                with self._stats_lock:
                    self._stats["skipped"] += 1
                continue

            if not self.limiter.try_claim(action_id):
                if os.path.exists(clip_path):
                    os.remove(clip_path)
                self.db.update_job_status(job["job_id"], "skipped")
                self.ann_queue.task_done()
                continue

            success = self.extractor.process(job, clip_path)

            if success:
                self.limiter.increment(action_id)
                with self._stats_lock:
                    self._stats["annotated"] += 1
            else:
                self.limiter.release(action_id)
                with self._stats_lock:
                    self._stats["failed_ann"] += 1

                self._handle_failed_job(job, "annotation_failed")

            self.ann_queue.task_done()

        print(f"[{name}] Done")

    def _monitor_loop(self):
        while not self._shutdown.is_set():
            time.sleep(30)
            self._print_progress()

    def _print_progress(self):
        with self._stats_lock:
            s = dict(self._stats)
        q   = self.ann_queue.qsize()
        tmp = self._temp_disk_mb()

        print(f"\n{'─'*60}")
        print(f"  Mode: {self.config.get('download_mode', 'hybrid_safe')}")
        print(f"  Queue: {q}/{self.config.get('annotation_queue_maxsize', 8)} "
              f"| Temp disk: {tmp:.1f}MB")
        print(f"  DL={s['downloaded']} ANN={s['annotated']} "
              f"REPLACED={s['replaced']} NON_TRIM={s['non_trimmable']} "
              f"DEAD={s['dead']} FAIL_ANN={s['failed_ann']}")
        print(self.limiter.status())
        print(f"{'─'*60}\n")

    def _print_final(self):
        print(f"\n{'='*60}")
        print("PIPELINE COMPLETE")
        print(f"{'='*60}")
        with self._stats_lock:
            for k, v in self._stats.items():
                print(f"  {k:20s}: {v}")
        print(f"\nPer-class results:")
        print(self.limiter.status())

    def _temp_disk_mb(self) -> float:
        d = self.config["temp_clip_dir"]
        if not os.path.exists(d):
            return 0.0
        return sum(
            os.path.getsize(os.path.join(d, f)) / 1e6
            for f in os.listdir(d)
            if os.path.isfile(os.path.join(d, f))
        )

    def _sigterm(self, *_):
        print("\n[SIGTERM] Graceful shutdown...")
        self._shutdown.set()
