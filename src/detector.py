from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class Detection:
    bbox: Tuple[float, float, float, float]
    score: float
    class_name: str = "cat"


class CatDetector:
    """YOLO cat detector with safe fallback."""

    def __init__(
        self,
        detector_type: str = "ultralytics",
        weights: str = "",
        score_threshold: float = 0.25,
        max_detections: int = 10,
        device: str = "cpu",
    ) -> None:
        self.detector_type = detector_type
        self.weights = weights
        self.score_threshold = score_threshold
        self.max_detections = max(1, int(max_detections))
        self.device = device
        self.model = None

        if detector_type == "ultralytics" and weights:
            try:
                from ultralytics import YOLO

                self.model = YOLO(weights)
            except Exception:
                self.model = None

    def infer(self, frame: np.ndarray) -> List[Detection]:
        if self.model is None:
            return []

        results = self.model.predict(source=frame, verbose=False, device=self.device)
        dets: List[Detection] = []

        for r in results:
            if r.boxes is None:
                continue
            names = r.names if hasattr(r, "names") else {}

            for box in r.boxes:
                cls_id = int(box.cls.item()) if box.cls is not None else -1
                cls_name = names.get(cls_id, str(cls_id)).lower() if isinstance(names, dict) else str(cls_id)

                # cat-only
                if cls_name != "cat" and cls_id not in {15}:
                    continue

                score = float(box.conf.item()) if box.conf is not None else 0.0
                if score < self.score_threshold:
                    continue

                xyxy = box.xyxy[0].tolist()
                dets.append(
                    Detection(
                        bbox=tuple(float(v) for v in xyxy),
                        score=score,
                        class_name="cat",
                    )
                )

        dets.sort(key=lambda x: x.score, reverse=True)
        return dets[: self.max_detections]
