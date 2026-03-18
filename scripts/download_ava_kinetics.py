"""
Download AVA-Kinetics videos and annotations.
Uses yt-dlp for YouTube video downloads.
State tracked in SQLite DB for idempotent re-runs.
"""
import logging
import pandas as pd
from pathlib import Path
import tarfile
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

from utils.db_manager import DBManager
from utils.class_registry import ClassRegistry
from utils.config_loader import get_mirror_urls
from utils.download_manager import download_with_mirror_fallback

log = logging.getLogger("download_ava_kinetics")

AVA_KINETICS_ANNOTATION_KEYS = {
    "ava_kinetics_train_v1.0.csv": "ava_kinetics_train_v1_0",
    "ava_kinetics_val_v1.0.csv": "ava_kinetics_val_v1_0",
}

def _download_annotations(data_dir: str, max_retries: int = 3):
    """Download AVA-Kinetics annotation CSVs using S3 as primary and mirrors as fallback."""
    ann_dir = Path(data_dir) / "annotations" / "ava_kinetics"
    ann_dir.mkdir(parents=True, exist_ok=True)

    # First attempt to use the S3 tarball
    s3_tar_key = "ava_kinetics_v1_0_tar"
    s3_tar_dest = ann_dir / "ava_kinetics_v1_0.tar.gz"
    
    all_present = all((ann_dir / k).exists() for k in AVA_KINETICS_ANNOTATION_KEYS)
    if all_present:
        log.info("All annotations already present.")
        return

    s3_urls = get_mirror_urls(s3_tar_key)
    s3_success = False
    if s3_urls:
        if download_with_mirror_fallback(s3_urls, s3_tar_dest, max_retries=max_retries):
            log.info("Successfully downloaded S3 tarball, extracting...")
            try:
                with tarfile.open(s3_tar_dest, "r:gz") as tar:
                    tar.extractall(path=ann_dir)
                
                # The tarball structure has 'ava_kinetics_v1_0/kinetics_train_v1.0.csv'
                extracted_dir = ann_dir / "ava_kinetics_v1_0"
                if (extracted_dir / "kinetics_train_v1.0.csv").exists():
                    shutil.copy(extracted_dir / "kinetics_train_v1.0.csv", ann_dir / "ava_kinetics_train_v1.0.csv")
                if (extracted_dir / "kinetics_val_v1.0.csv").exists():
                    shutil.copy(extracted_dir / "kinetics_val_v1.0.csv", ann_dir / "ava_kinetics_val_v1.0.csv")
                
                s3_success = True
                
                # Cleanup
                s3_tar_dest.unlink(missing_ok=True)
                shutil.rmtree(extracted_dir, ignore_errors=True)
                
            except Exception as e:
                log.error(f"Failed to extract S3 tarball: {e}")
                s3_success = False
    
    # Fallback to individual file downloads if S3 fails or is incomplete
    for filename, config_key in AVA_KINETICS_ANNOTATION_KEYS.items():
        dest = ann_dir / filename
        if dest.exists():
            log.info(f"Annotation already present: {filename}")
            continue

        log.info(f"Falling back to mirror for {filename}...")
        urls = get_mirror_urls(config_key)
        if not urls:
            log.error(f"No mirror URLs found for {config_key}")
            continue

        if download_with_mirror_fallback(urls, dest, max_retries=max_retries):
            log.info(f"Downloaded annotation: {filename}")
        else:
            log.error(f"Failed to download {filename} from all mirrors")


def _download_video(video_id: str, output_dir: str,
                    db: DBManager, dataset: str,
                    yt_dlp_format: str, max_retries: int) -> str:
    """Download a single YouTube video clip using yt-dlp.
    
    Returns: "done" | "skipped" | "failed"
    """
    if db.is_downloaded(video_id, dataset):
        return "skipped"

    db.mark_download_start(video_id, dataset)

    try:
        import subprocess
        output_path = Path(output_dir) / f"{video_id}.mp4"
        
        cmd = [
            "yt-dlp",
            f"https://www.youtube.com/watch?v={video_id}",
            "-o", str(output_path),
            "-f", yt_dlp_format,
            "--merge-output-format", "mp4",
            "--no-playlist",
            "--quiet",
            "--retries", str(max_retries),
        ]
        
        result = None
        for attempt in range(max_retries):
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if result.returncode == 0 and output_path.exists():
                break
            if attempt < max_retries - 1:
                log.warning(f"Retry {attempt+1}/{max_retries} for {video_id}")
                output_path.unlink(missing_ok=True)

        if result and result.returncode == 0 and output_path.exists():
            import cv2
            cap = cv2.VideoCapture(str(output_path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = total / fps if fps > 0 else 0
            cap.release()

            db.mark_download_done(video_id, dataset, "youtube",
                                  str(output_path), duration)
            return "done"
        else:
            err_msg = result.stderr[:500] if result and result.stderr else "Unknown error"
            db.mark_download_failed(video_id, dataset, err_msg)
            return "failed"

    except Exception as e:
        db.mark_download_failed(video_id, dataset, str(e))
        return "failed"


def download_ava_kinetics(config, selected_registry=None):
    """
    Main download function for AVA-Kinetics dataset.

    Parameters
    ----------
    config             : TrainingConfig
    selected_registry  : ClassRegistry subset (only selected classes).
                         If None, uses all classes from config.
    """
    log.info("Downloading AVA-Kinetics dataset")

    if selected_registry is None:
        selected_registry = ClassRegistry(config.class_config)

    # 1. Download annotations
    max_retries = getattr(config, 'download_max_retries', 3)
    _download_annotations(config.data_dir, max_retries=max_retries)

    # 2. Parse annotations to get video IDs — filtered to selected classes
    ann_dir = Path(config.data_dir) / "annotations" / "ava_kinetics"
    video_ids = set()
    for csv_file in ann_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_file, header=None,
                             names=["video_id", "timestamp", "x1", "y1",
                                    "x2", "y2", "action_id", "person_id"])
            df = selected_registry.filter_annotations(df)
            video_ids.update(df["video_id"].unique())
        except Exception as e:
            log.warning(f"Could not parse {csv_file}: {e}")

    if not video_ids:
        log.warning("No video IDs found in annotations for selected classes")
        return

    # Sort for deterministic ordering in test mode
    video_ids = sorted(video_ids)
    if config.test_mode:
        video_ids = video_ids[:config.test_max_videos]

    log.info(f"Classes selected: {selected_registry.class_names}")
    log.info(f"Found {len(video_ids)} unique video IDs to download")

    # 3. Download videos
    output_dir = Path(config.data_dir) / "raw" / "ava_kinetics" / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    from utils.system_checks import check_disk_before_download
    if not check_disk_before_download(video_ids, str(output_dir), avg_video_mb=150.0):
        log.warning("Skipping download due to low disk space.")
        return

    db = DBManager(config.state_db)

    # Register existing files on disk (don't pre-mark downloads - let worker do it)
    for vid in video_ids:
        if not db.is_downloaded(vid, "ava_kinetics"):
            existing = _find_existing_video(output_dir, vid)
            if existing:
                log.info(f"Found existing file for {vid} — marking done")
                db.mark_download_done(vid, "ava_kinetics", "existing_file",
                                      str(existing), 0.0)

    # Download with thread pool
    yt_dlp_format = getattr(config, 'yt_dlp_format', "bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height<=480]")
    success, failed, skipped = 0, 0, 0
    with ThreadPoolExecutor(max_workers=getattr(config, 'download_workers', 4)) as executor:
        futures = {
            executor.submit(_download_video, vid, str(output_dir),
                          db, "ava_kinetics", yt_dlp_format, max_retries): vid
            for vid in video_ids
        }
        for future in tqdm(as_completed(futures), total=len(futures),
                          desc="Downloading"):
            result = future.result()
            if result == "skipped":
                skipped += 1
            elif result == "done":
                success += 1
            else:
                failed += 1

    log.info(f"Download complete: {success} new, {skipped} skipped, {failed} failed")


def _find_existing_video(video_dir: Path, video_id: str):
    """Check if a video file already exists on disk."""
    for ext in (".mp4", ".avi", ".mkv", ".webm"):
        p = video_dir / f"{video_id}{ext}"
        if p.exists():
            return p
    # Also try files that start with video_id (yt-dlp may add suffix)
    matches = list(video_dir.glob(f"{video_id}*"))
    return matches[0] if matches else None

