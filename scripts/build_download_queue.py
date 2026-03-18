import csv
import random
import uuid
import os
import urllib.request
import tarfile
import shutil

def download_and_extract_csv(csv_path: str):
    """Downloads the AVA-Kinetics annotation file if it doesn't exist."""
    dest_dir = os.path.dirname(csv_path)
    os.makedirs(dest_dir, exist_ok=True)
    
    url = "https://s3.amazonaws.com/kinetics/700_2020/annotations/ava_kinetics_v1_0.tar.gz"
    tar_path = os.path.join(dest_dir, "ava_kinetics_v1_0.tar.gz")
    
    # Check if tar already downloaded
    if not os.path.exists(tar_path):
        print(f"[Info] Downloading AVA-Kinetics annotations from {url}...")
        try:
            urllib.request.urlretrieve(url, tar_path)
        except Exception as e:
            print(f"[Error] Failed to download annotations: {e}")
            return False
            
    print(f"[Info] Extracting {tar_path}...")
    try:
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(path=dest_dir)
            
        # Re-map the extracted kinetic names to the config ones
        extracted_dir = os.path.join(dest_dir, "ava_kinetics_v1_0")
        if os.path.exists(os.path.join(extracted_dir, "kinetics_train_v1.0.csv")):
            shutil.copy(os.path.join(extracted_dir, "kinetics_train_v1.0.csv"), 
                        os.path.join(dest_dir, "ava_kinetics_train_v1.0.csv"))
        if os.path.exists(os.path.join(extracted_dir, "kinetics_val_v1.0.csv")):
            shutil.copy(os.path.join(extracted_dir, "kinetics_val_v1.0.csv"), 
                        os.path.join(dest_dir, "ava_kinetics_val_v1.0.csv"))
        print("[Info] Extraction complete. Files mapped correctly.")
    except Exception as e:
        print(f"[Error] Failed to extract annotations: {e}")
        return False
    return True

def build_download_queue(csv_path: str, target_class_ids: list, max_per_class: int, reserve_multiplier: int = 3):
    primary_jobs = []
    reserve_jobs = []
    
    # Read CSV and build jobs
    # Mocking logic for the missing actual extraction. Wait let's just make it simple
    jobs_by_class = {cid: [] for cid in target_class_ids}
    
    if not os.path.exists(csv_path):
        print(f"Warning: CSV not found at {csv_path}. Attempting to download...")
        success = download_and_extract_csv(csv_path)
        if not success or not os.path.exists(csv_path):
            print(f"[Error] Still cannot find or download CSV at {csv_path}")
            return primary_jobs, reserve_jobs
    
    try:
        with open(csv_path, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                if len(row) >= 7:
                    video_id = row[0]
                    # Ava Kinetics dataset uses middle timestamp. Default window is usually 10s.
                    mid_time = float(row[1])
                    start_sec = max(0, mid_time - 5.0)
                    end_sec = mid_time + 5.0
                    action_id = int(row[6])
                    
                    if action_id in target_class_ids:
                        job = {
                            "job_id": str(uuid.uuid4()),
                            "video_id": video_id,
                            "timestamp": mid_time,
                            "action_id": action_id,
                            "start_sec": start_sec,
                            "end_sec": end_sec,
                            "bbox_x1": float(row[2]),
                            "bbox_y1": float(row[3]),
                            "bbox_x2": float(row[4]),
                            "bbox_y2": float(row[5])
                        }
                        jobs_by_class[action_id].append(job)
    except FileNotFoundError:
        print(f"Warning: CSV not found {csv_path}")
        return primary_jobs, reserve_jobs
        
    for cid, jobs in jobs_by_class.items():
        random.shuffle(jobs)
        primary_jobs.extend(jobs[:max_per_class])
        reserve_jobs.extend(jobs[max_per_class:max_per_class + (max_per_class * reserve_multiplier)])
        
    return primary_jobs, reserve_jobs
