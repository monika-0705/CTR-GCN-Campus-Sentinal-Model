import yt_dlp, os, math, time
from downloaders.base_downloader import BaseDownloader
from utils.download_errors import classify_error
from utils.clip_validator import validate_clip

class YouTubeTrimmedDownloader(BaseDownloader):
    """
    Downloads YouTube clips ONLY when DASH segmented format
    is available. Returns None immediately for non-DASH videos.
    This guarantees only small trimmed clips hit disk.
    """

    SOURCE_NAME = "youtube_trimmed"

    def download(self, job: dict) -> tuple[str | None, str]:
        video_id  = job["video_id"]
        start_sec = job["start_sec"]
        end_sec   = job["end_sec"]
        out_path  = self._clip_path(job, "yt_trim")
        q         = self.config["video_quality"]

        if os.path.exists(out_path):
            return out_path, self.SOURCE_NAME

        url = f"https://www.youtube.com/watch?v={video_id}"

        ydl_opts = {
            "format": (
                f"bestvideo[height<={q}][ext=mp4][vcodec^=avc]"
                f"+bestaudio[ext=m4a]"
                f"/bestvideo[height<={q}][ext=mp4]"
                f"+bestaudio[ext=m4a]"
            ),
            "download_sections":       {"*": [f"{start_sec}-{end_sec}"]},
            "force_keyframes_at_cuts": False,
            "outtmpl":        out_path,
            "quiet":          True,
            "no_warnings":    True,
            "retries":        2,
            "socket_timeout": self.config.get("download_timeout_sec", 60),
            "postprocessors": [{
                "key":            "FFmpegVideoConvertor",
                "preferedformat": "mp4"
            }],
            "format_sort": ["vcodec:avc", "proto:https"],
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            if not os.path.exists(out_path):
                return None, "no_output"

            valid, reason = validate_clip(
                out_path, job,
                max_size_mb = self.config.get("max_clip_size_mb", 80)
            )
            if not valid:
                os.remove(out_path)
                return None, f"validation_failed:{reason}"

            return out_path, self.SOURCE_NAME

        except yt_dlp.utils.DownloadError as e:
            err_type = classify_error(str(e))

            if err_type == "permanent":
                self.db.mark_video_dead(video_id, reason=str(e)[:200])
                return None, "permanent"

            elif "requested format not available" in str(e).lower():
                self.db.set_trimmability(
                    video_id, False, "no_dash_format"
                )
                return None, "non_trimmable"

            elif err_type == "temporary":
                return self._retry(job, out_path, ydl_opts)

            return None, "unknown"

    def _retry(self, job, out_path, ydl_opts) -> tuple[str | None, str]:
        attempts = job.get("yt_attempts", 0)
        max_ret  = self.config.get("max_retries_temporary", 3)

        if attempts >= max_ret:
            return None, "max_retries"

        delay = self.config.get("retry_base_delay_sec", 30) * math.pow(2, attempts)
        print(f"[YT_TRIM] Retry {attempts+1}/{max_ret} "
              f"for {job['video_id']} in {delay:.0f}s")
        time.sleep(delay)
        job["yt_attempts"] = attempts + 1

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([f"https://www.youtube.com/watch?v={job['video_id']}"])
            return (out_path if os.path.exists(out_path) else None,
                    self.SOURCE_NAME)
        except Exception:
            return None, "retry_failed"
