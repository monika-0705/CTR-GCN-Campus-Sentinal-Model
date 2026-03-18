import boto3, os
from botocore import UNSIGNED
from botocore.config import Config
from downloaders.base_downloader import BaseDownloader

class S3Downloader(BaseDownloader):
    """
    Downloads pre-cut clips from Kinetics S3 bucket.
    Clips are already trimmed — no full video download ever.
    """

    SOURCE_NAME = "kinetics_s3"

    def __init__(self, config, db, temp_dir):
        super().__init__(config, db, temp_dir)
        self.s3 = boto3.client(
            "s3",
            region_name = config.get("s3_region", "us-east-1"),
            config      = Config(signature_version=UNSIGNED)
        )
        self.bucket = config["s3_bucket"]
        self.prefix = config["s3_prefix"]

    def download(self, job: dict) -> tuple[str | None, str]:
        video_id = job["video_id"]
        out_path = self._clip_path(job, "s3")

        if os.path.exists(out_path):
            return out_path, self.SOURCE_NAME

        s3_keys = [
            f"{self.prefix}{video_id}.mp4",
            f"{self.prefix}{video_id[:2]}/{video_id}.mp4",
        ]

        for key in s3_keys:
            try:
                self.s3.download_file(self.bucket, key, out_path)
                if os.path.exists(out_path):
                    trimmed = self._trim_if_needed(out_path, job)
                    return trimmed, self.SOURCE_NAME
            except self.s3.exceptions.NoSuchKey:
                continue
            except Exception as e:
                print(f"[S3] {video_id}: {e}")
                continue

        return None, "s3_not_found"

    def _trim_if_needed(self, clip_path: str, job: dict) -> str:
        import subprocess
        from utils.clip_validator import get_duration

        duration = get_duration(clip_path)
        expected = job["end_sec"] - job["start_sec"]

        if duration <= expected * 1.5:
            return clip_path

        trimmed = clip_path.replace(".mp4", "_trimmed.mp4")
        cmd = [
            "ffmpeg", "-y",
            "-ss", str(job["start_sec"]),
            "-i",  clip_path,
            "-t",  str(expected),
            "-c:v", "copy", "-c:a", "copy",
            trimmed
        ]
        subprocess.run(cmd, capture_output=True, timeout=60)
        os.remove(clip_path)
        return trimmed if os.path.exists(trimmed) else clip_path
