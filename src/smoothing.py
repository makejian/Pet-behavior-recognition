from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


class OneEuroFilter:
    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev: Optional[np.ndarray] = None
        self.dx_prev: Optional[np.ndarray] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def __call__(self, x: np.ndarray, dt: float) -> np.ndarray:
        if self.x_prev is None:
            self.x_prev = x.copy()
            self.dx_prev = np.zeros_like(x)
            return x

        dx = (x - self.x_prev) / max(dt, 1e-6)
        alpha_d = self._alpha(self.d_cutoff, dt)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self.dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        alpha = 1.0 / (1.0 + (1.0 / (2.0 * np.pi * cutoff)) / max(dt, 1e-6))
        x_hat = alpha * x + (1.0 - alpha) * self.x_prev

        self.x_prev = x_hat
        self.dx_prev = dx_hat
        return x_hat


@dataclass
class TrackState:
    track_id: int
    last_bbox: Tuple[float, float, float, float]
    last_keypoints: Optional[np.ndarray] = None
    last_scores: Optional[np.ndarray] = None
    last_frame_idx: int = -1
    filter_obj: OneEuroFilter = field(default_factory=OneEuroFilter)
    bone_lengths: Dict[Tuple[int, int], float] = field(default_factory=dict)


class TemporalStabilizer:
    def __init__(
        self,
        edges: List[Tuple[int, int]],
        min_cutoff: float,
        beta: float,
        d_cutoff: float,
        conf_threshold: float,
        max_interp_gap: int,
        bone_constraint_enabled: bool,
        bone_tolerance_ratio: float,
        max_keypoint_jump_ratio: float,
    ):
        self.edges = edges
        self.conf_threshold = conf_threshold
        self.max_interp_gap = max_interp_gap
        self.bone_constraint_enabled = bone_constraint_enabled
        self.bone_tolerance_ratio = bone_tolerance_ratio
        self.max_keypoint_jump_ratio = max_keypoint_jump_ratio
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff

    def stabilize(
        self,
        track: TrackState,
        keypoints: np.ndarray,
        scores: np.ndarray,
        frame_idx: int,
        fps: float,
    ) -> np.ndarray:
        dt = 1.0 / max(fps, 1e-6)

        if track.last_keypoints is not None:
            gap = frame_idx - track.last_frame_idx
            low_conf = scores < self.conf_threshold
            can_borrow = low_conf.copy()
            if track.last_scores is not None:
                can_borrow &= track.last_scores >= self.conf_threshold
            if gap <= self.max_interp_gap:
                keypoints[can_borrow] = track.last_keypoints[can_borrow]

            if self.max_keypoint_jump_ratio > 0:
                x1, y1, x2, y2 = track.last_bbox
                scale = max(1.0, max(x2 - x1, y2 - y1))
                max_jump = self.max_keypoint_jump_ratio * scale
                jumps = np.linalg.norm(keypoints - track.last_keypoints, axis=1)
                jump_mask = jumps > max_jump
                keypoints[jump_mask] = track.last_keypoints[jump_mask]

        filtered = track.filter_obj(keypoints, dt)

        if self.bone_constraint_enabled:
            filtered = self._apply_bone_constraints(filtered, track)

        track.last_keypoints = filtered.copy()
        track.last_scores = scores.copy()
        track.last_frame_idx = frame_idx

        return filtered

    def _apply_bone_constraints(self, keypoints: np.ndarray, track: TrackState) -> np.ndarray:
        corrected = keypoints.copy()

        for e in self.edges:
            i, j = e
            pi = corrected[i]
            pj = corrected[j]
            vec = pj - pi
            length = float(np.linalg.norm(vec))
            if length < 1e-6:
                continue

            if e not in track.bone_lengths:
                track.bone_lengths[e] = length
                continue

            ref = track.bone_lengths[e]
            lower = ref * (1.0 - self.bone_tolerance_ratio)
            upper = ref * (1.0 + self.bone_tolerance_ratio)

            if lower <= length <= upper:
                track.bone_lengths[e] = 0.9 * ref + 0.1 * length
                continue

            target_len = np.clip(length, lower, upper)
            direction = vec / length
            corrected[j] = pi + direction * target_len

        return corrected
