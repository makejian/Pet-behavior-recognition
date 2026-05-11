from __future__ import annotations

from collections import Counter, deque
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


class BehaviorRecognizer:
    def __init__(
        self,
        window_size: int = 10,
        debounce_frames: int = 5,
        min_confidence: float = 0.55,
        vote_window: int = 8,
    ):
        self.window_size = window_size
        self.debounce_frames = max(1, int(debounce_frames))
        self.min_confidence = float(min_confidence)
        self.vote_window = max(1, int(vote_window))
        self.history: Dict[int, Deque[dict]] = {}
        self.model = None
        self.last_label: Dict[int, str] = {}
        self.last_conf: Dict[int, float] = {}
        self.candidate_label: Dict[int, str] = {}
        self.candidate_count: Dict[int, int] = {}
        self.label_history: Dict[int, Deque[str]] = {}

    def load_model(self, model_path: str) -> None:
        _ = model_path
        self.model = None

    def predict_with_model(self, features: dict) -> Optional[Tuple[str, float]]:
        _ = features
        return None

    def predict(
        self,
        track_id: int,
        bbox: List[float],
        keypoints: np.ndarray,
        frame_idx: int,
    ) -> Tuple[str, float]:
        if track_id not in self.history:
            self.history[track_id] = deque(maxlen=self.window_size)
        if track_id not in self.label_history:
            self.label_history[track_id] = deque(maxlen=self.vote_window)

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        bw = max(1.0, bbox[2] - bbox[0])
        bh = max(1.0, bbox[3] - bbox[1])

        self.history[track_id].append(
            {
                "frame_idx": frame_idx,
                "bbox": bbox,
                "center": (cx, cy),
                "w": bw,
                "h": bh,
                "keypoints": keypoints,
            }
        )

        model_out = self.predict_with_model({"history": list(self.history[track_id])})
        if model_out is not None:
            raw_label, raw_conf = model_out
        else:
            raw_label, raw_conf = self._rule_predict(track_id)

        return self._debounce(track_id, raw_label, raw_conf)

    def _rule_predict(self, track_id: int) -> Tuple[str, float]:
        seq = list(self.history[track_id])
        if len(seq) < 2:
            return "unknown", 0.2

        p0 = seq[-2]
        p1 = seq[-1]
        dx = p1["center"][0] - p0["center"][0]
        dy = p1["center"][1] - p0["center"][1]
        speed = float(np.sqrt(dx * dx + dy * dy))
        bw = p1["w"]
        bh = p1["h"]
        aspect = bh / max(1.0, bw)

        if abs(dy) > 0.08 * bh and speed > 0.05 * bw:
            return "jump", 0.75

        if self._is_grooming(seq):
            return "grooming", 0.80

        if speed < 0.01 * bw and aspect < 0.75:
            return "lie", 0.80

        if speed < 0.02 * bw and 0.75 <= aspect <= 1.35:
            return "sit", 0.72

        if speed > 0.12 * bw:
            return "run", 0.85

        if 0.04 * bw < speed <= 0.12 * bw:
            return "walk", 0.76

        if aspect > 1.35 and speed < 0.04 * bw:
            return "stand", 0.60

        return "unknown", 0.30

    def _debounce(self, track_id: int, raw_label: str, raw_conf: float) -> Tuple[str, float]:
        if raw_conf < self.min_confidence:
            raw_label = "unknown"
            raw_conf = min(raw_conf, 0.5)

        prev_label = self.last_label.get(track_id, "unknown")
        prev_conf = self.last_conf.get(track_id, 0.2)

        if raw_label == prev_label:
            self.last_label[track_id] = raw_label
            self.last_conf[track_id] = raw_conf
            self.candidate_label[track_id] = raw_label
            self.candidate_count[track_id] = self.debounce_frames
            return self._vote_label(track_id, raw_label, raw_conf)

        cand = self.candidate_label.get(track_id)
        cnt = self.candidate_count.get(track_id, 0)
        if cand == raw_label:
            cnt += 1
        else:
            cand = raw_label
            cnt = 1

        self.candidate_label[track_id] = cand
        self.candidate_count[track_id] = cnt

        if cnt >= self.debounce_frames:
            self.last_label[track_id] = raw_label
            self.last_conf[track_id] = raw_conf
            return self._vote_label(track_id, raw_label, raw_conf)

        return self._vote_label(track_id, prev_label, prev_conf)

    def _vote_label(self, track_id: int, label: str, conf: float) -> Tuple[str, float]:
        hist = self.label_history.setdefault(track_id, deque(maxlen=self.vote_window))
        hist.append(label)
        if not hist:
            return label, conf

        cnt = Counter(hist)
        voted = cnt.most_common(1)[0][0]
        if voted != label:
            conf = min(conf, 0.65)
        return voted, conf

    def _is_grooming(self, seq: List[dict]) -> bool:
        check = seq[-min(4, len(seq)) :]
        close_count = 0

        for item in check:
            kps = item["keypoints"]
            if len(kps) < 7:
                continue

            head = kps[0]
            paw_l = kps[5]
            paw_r = kps[6]
            body_scale = max(1.0, item["h"])

            dl = np.linalg.norm(head - paw_l)
            dr = np.linalg.norm(head - paw_r)
            if min(dl, dr) < 0.25 * body_scale:
                close_count += 1

        return close_count >= max(2, len(check) - 1)
