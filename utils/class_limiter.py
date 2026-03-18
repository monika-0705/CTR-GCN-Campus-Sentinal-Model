import threading

class ClassLimiter:
    def __init__(self, db, targets: dict, names_map: dict = None):
        self.db = db
        self.targets = targets
        self.counts = {cid: 0 for cid in targets}
        self.lock = threading.Lock()
        self.names_map = names_map or {}
        
        # Initialize counts from db
        stats = self.db.get_class_stats()
        for cid, stat in stats.items():
            if cid in self.counts:
                self.counts[cid] = stat["done"]

    def is_full(self, action_id: int) -> bool:
        with self.lock:
            return self.counts.get(action_id, 0) >= self.targets.get(action_id, 0)

    def all_classes_full(self) -> bool:
        with self.lock:
            for cid, target in self.targets.items():
                if self.counts.get(cid, 0) < target:
                    return False
            return True

    def try_claim(self, action_id: int) -> bool:
        with self.lock:
            if self.counts.get(action_id, 0) >= self.targets.get(action_id, 0):
                return False
            return True # Note: We do not increment here. We increment on success.

    def increment(self, action_id: int):
        with self.lock:
            self.counts[action_id] = self.counts.get(action_id, 0) + 1
            self.db.increment_class_count(action_id)

    def release(self, action_id: int):
        pass # Handle failed claim if we used try_claim to increment

    def status(self) -> str:
        s = []
        with self.lock:
            for cid, target in self.targets.items():
                name = f" ({self.names_map[cid]})" if cid in self.names_map else ""
                s.append(f"  Class {cid}{name}: {self.counts.get(cid, 0)}/{target}")
        return "\n".join(s)
