import yt_dlp, os, subprocess, json
from downloaders.base_downloader import BaseDownloader
from utils.download_errors import classify_error

class YouTubeFullDownloader(BaseDownloader):
    """
    Downloads YouTube video in any available format.
    If full video is downloaded, trims to clip window with ffmpeg.
    WARNING: Can use significant disk space temporarily.
    """

    SOURCE_NAME = "youtube_full"

    def download(self, job: dict) -> tuple[str | None, str]:
        video_id  = job["video_id"]
        start_sec = job["start_sec"]
        end_sec   = job["end_sec"]
        duration  = end_sec - start_sec
        q         = self.config["video_quality"]

        full_path    = self._clip_path(job, "yt_full_raw")
        trimmed_path = self._clip_path(job, "yt_full")

        if os.path.exists(trimmed_path):
            return trimmed_path, self.SOURCE_NAME

        url = f"https://www.youtube.com/watch?v={video_id}"

        ydl_opts = {
            "format": (
                f"bestvideo[height<={q}][ext=mp4]"
                f"+bestaudio[ext=m4a]"
                f"/best[height<={q}]"
            ),
            "outtmpl":        full_path,
            "quiet":          True,
            "no_warnings":    True,
            "retries":        2,
            "socket_timeout": self.config.get("download_timeout_sec", 60),
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.download([url])

            if not os.path.exists(full_path):
                return None, "no_output"

            success = self._ffmpeg_trim(
                full_path, trimmed_path,
                start_sec, duration
            )

            os.remove(full_path)

            return (trimmed_path, self.SOURCE_NAME) if success                    else (None, "trim_failed")

        except yt_dlp.utils.DownloadError as e:
            if classify_error(str(e)) == "permanent":
                self.db.mark_video_dead(video_id, reason=str(e)[:200])
                return None, "permanent"
            return None, str(e)[:100]

    def _ffmpeg_trim(self, src: str, dst: str,
                     start: float, duration: float) -> bool:
        cmd = [
            "ffmpeg", "-y",
            "-ss",   str(start),
            "-i",    src,
            "-t",    str(duration),
            "-c:v",  "copy",
            "-c:a",  "copy",
            "-avoid_negative_ts", "make_zero",
            dst
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True,
                text=True, timeout=120
            )
            return result.returncode == 0 and os.path.exists(dst)
        except subprocess.TimeoutExpired:
            return False
