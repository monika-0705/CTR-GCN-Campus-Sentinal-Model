from abc import ABC, abstractmethod

class BaseDownloader(ABC):

    def __init__(self, config, db, temp_dir):
        self.config   = config
        self.db       = db
        self.temp_dir = temp_dir

    @abstractmethod
    def download(self, job: dict) -> tuple[str | None, str]:
        """
        Returns: (clip_path, source_name) or (None, reason)
        """
        pass

    def _clip_path(self, job: dict, suffix: str) -> str:
        import os
        return os.path.join(
            self.temp_dir,
            f"{job['video_id']}_{job['start_sec']:.1f}_{suffix}.mp4"
        )
