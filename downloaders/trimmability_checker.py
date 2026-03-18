import yt_dlp
import threading

class TrimmabilityChecker:
    DASH_PROTOCOLS  = {"https", "http_dash_segments"}
    DASH_EXTENSIONS = {"mp4", "webm"}

    def __init__(self, db, timeout_sec: int = 15):
        self.db          = db
        self.timeout_sec = timeout_sec
        self._lock       = threading.Lock()

    def is_trimmable(self, video_id: str) -> tuple[bool, str]:
        cached = self.db.get_trimmability(video_id)
        if cached is not None:
            return cached, "cached"

        result, fmt = self._probe_youtube(video_id)

        self.db.set_trimmability(video_id, result, fmt)
        return result, fmt

    def _probe_youtube(self, video_id: str) -> tuple[bool, str]:
        url = f"https://www.youtube.com/watch?v={video_id}"

        ydl_opts = {
            "quiet":            True,
            "no_warnings":      True,
            "skip_download":    True,
            "socket_timeout":   self.timeout_sec,
            "format": (
                "bestvideo[height<=480][ext=mp4]"
                "+bestaudio[ext=m4a]"
                "/bestvideo[height<=480]+bestaudio"
                "/best[height<=480]"
            ),
        }

        try:
            with self._lock:
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(url, download=False)

            if not info:
                return False, "no_info"

            fmt      = info.get("format_note", "")
            protocol = info.get("protocol", "")
            ext      = info.get("ext", "")
            vcodec   = info.get("vcodec", "")

            is_dash = (
                protocol in self.DASH_PROTOCOLS
                or "dash" in fmt.lower()
                or "dash" in protocol.lower()
                or (ext in self.DASH_EXTENSIONS
                    and "avc" in vcodec.lower())
            )

            format_note = f"protocol={protocol} fmt={fmt} ext={ext}"
            return is_dash, format_note

        except Exception as e:
            return False, f"probe_error: {str(e)[:100]}"
