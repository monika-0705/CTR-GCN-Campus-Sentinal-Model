import os, subprocess, json

def get_duration(clip_path: str) -> float:
    cmd = [
        "ffprobe", "-v", "quiet",
        "-print_format", "json",
        "-show_format", clip_path
    ]
    try:
        result = subprocess.run(
            cmd, capture_output=True,
            text=True, timeout=10
        )
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception:
        return 0.0

def get_size_mb(clip_path: str) -> float:
    try:
        return os.path.getsize(clip_path) / 1e6
    except Exception:
        return 0.0

def validate_clip(
    clip_path: str,
    job: dict,
    max_size_mb: float = 80.0
) -> tuple[bool, str]:
    if not os.path.exists(clip_path):
        return False, "file_missing"

    size_mb = get_size_mb(clip_path)
    if size_mb == 0:
        return False, "empty_file"

    if size_mb > max_size_mb:
        return False, f"too_large:{size_mb:.1f}MB"

    expected = job["end_sec"] - job["start_sec"]
    actual   = get_duration(clip_path)

    if actual == 0:
        return False, "no_duration"

    if actual > expected * 3:
        return False, f"too_long:{actual:.1f}s_expected_{expected:.1f}s"

    return True, "ok"
