from downloaders.youtube_trimmed_downloader import YouTubeTrimmedDownloader
from downloaders.youtube_full_downloader    import YouTubeFullDownloader
from downloaders.s3_downloader              import S3Downloader
from downloaders.wayback_downloader         import WaybackDownloader

MODE_CHAINS = {
    "youtube_trimmed": [
        YouTubeTrimmedDownloader,
    ],
    "youtube_all": [
        YouTubeTrimmedDownloader,
        YouTubeFullDownloader,
    ],
    "s3_only": [
        S3Downloader,
    ],
    "hybrid": [
        YouTubeTrimmedDownloader,
        WaybackDownloader,
        S3Downloader,
        YouTubeFullDownloader,
    ],
    "hybrid_safe": [
        YouTubeTrimmedDownloader,
        S3Downloader,
    ],
}

ON_NON_TRIMMABLE = {
    "youtube_trimmed": "replace",
    "youtube_all":     "download_and_trim",
    "s3_only":         "replace",
    "hybrid":          "download_and_trim",
    "hybrid_safe":     "replace",
}

class DownloadModeRouter:
    def __init__(self, config, db, temp_dir):
        self.config   = config
        self.db       = db
        self.mode     = config.get("download_mode", "hybrid_safe")

        chain_classes = MODE_CHAINS.get(self.mode, [])
        self.chain    = [
            cls(config, db, temp_dir)
            for cls in chain_classes
        ]

        self.on_non_trimmable = ON_NON_TRIMMABLE.get(
            self.mode, "replace"
        )

        print(f"[Router] Mode: {self.mode}")
        print(f"[Router] Chain: {[c.SOURCE_NAME for c in self.chain]}")
        print(f"[Router] On non-trimmable: {self.on_non_trimmable}")

    def download(self, job: dict) -> tuple[str | None, str, str]:
        video_id = job["video_id"]

        if self.db.is_video_dead(video_id):
            return None, "dead", "dead"

        non_trimmable_hit = False

        for downloader in self.chain:
            clip_path, reason = downloader.download(job)

            if clip_path and self._file_valid(clip_path):
                return clip_path, downloader.SOURCE_NAME, "success"

            if reason == "non_trimmable":
                non_trimmable_hit = True

                if self.on_non_trimmable == "replace":
                    return None, "non_trimmable", "replace"

                elif self.on_non_trimmable == "download_and_trim":
                    continue

            elif reason == "permanent":
                return None, "permanent", "replace"

        if non_trimmable_hit and self.on_non_trimmable == "replace":
            return None, "non_trimmable", "replace"

        self.db.mark_video_dead(video_id, reason="all_sources_failed")
        return None, "exhausted", "replace"

    def _file_valid(self, path: str) -> bool:
        import os
        return os.path.exists(path) and os.path.getsize(path) > 1000
