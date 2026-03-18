import os

class SkeletonExtractor:
    def __init__(self, config, db, npz_output_dir):
        self.config = config
        self.db = db
        self.npz_output_dir = npz_output_dir
        os.makedirs(self.npz_output_dir, exist_ok=True)
        
        # Load the real extractor
        from annotation.pose_estimator import PoseEstimator
        from annotation.joint_converter import batch_coco17_to_openpose18
        from annotation.extractor import SkeletonExtractor as RealExtractor
        from utils.class_registry import ClassRegistry
        
        class ConfigWrapper:
            def __init__(self, d):
                self.device = d.get("device", "cuda")
                self.data_dir = d.get("data_dir", "data")
                self.dataset = d.get("dataset", "ava_kinetics")
                
        # Initialize the real extractor logic underneath
        conf = ConfigWrapper(config)
        pose_estimator = PoseEstimator(conf)
        reg = ClassRegistry("configs/class_config.yaml")
        self.real_extractor = RealExtractor(pose_estimator, batch_coco17_to_openpose18, reg, conf)

    def process(self, job: dict, clip_path: str) -> bool:
        """Runs true extraction and discards the clip automatically."""
        if not os.path.exists(clip_path):
            return False

        try:
            import numpy as np
            bbox = np.array([job["box_x1"], job["box_y1"], job["box_x2"], job["box_y2"]])
            sample = self.real_extractor.extract_ava_sample(clip_path, 1.5, bbox, [job["action_id"]])
            if sample is None:
                return False
                
            npz_path = os.path.join(self.npz_output_dir, f"{job['job_id']}.npz")
            self.real_extractor.save_sample(sample, npz_path)
            self.db.update_job_status(job['job_id'], "done", npz_path=npz_path)
            return True
        except Exception as e:
            print(f"Error extracting: {e}")
            return False
        finally:
            if self.config.get("delete_clip_after_annotation", True):
                if os.path.exists(clip_path):
                    os.remove(clip_path)
