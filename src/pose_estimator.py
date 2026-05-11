from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np


@dataclass
class PoseResult:
    keypoints: np.ndarray  # [K, 2]
    scores: np.ndarray  # [K]


class CatPoseEstimator:
    """Cat pose estimator wrapper.

    - mmpose: top-down inference_topdown
    - stub: dummy keypoints fallback
    """

    def __init__(
        self,
        pose_type: str = "mmpose",
        weights: str = "",
        num_keypoints: int = 17,
        pose_config: str = "",
        device: str = "cpu",
    ) -> None:
        self.pose_type = pose_type
        self.weights = weights
        self.num_keypoints = int(num_keypoints)
        self.pose_config = pose_config
        self.device = device

        self.model = None
        self.inference_topdown = None
        self._warned_runtime_error = False

        if self.pose_type == "mmpose":
            self._init_mmpose()

    def _init_mmpose(self) -> None:
        if not self.weights or not self.pose_config:
            print("[CatPoseEstimator] missing pose_config/pose_weights, use dummy fallback")
            return

        if not Path(self.weights).exists() or not Path(self.pose_config).exists():
            print(
                f"[CatPoseEstimator] pose files not found: cfg={self.pose_config}, ckpt={self.weights}, use dummy fallback"
            )
            return

        try:
            from mmpose.apis import inference_topdown, init_model

            self.model = init_model(self.pose_config, self.weights, device=self.device)
            self.inference_topdown = inference_topdown
            print(f"[CatPoseEstimator] mmpose loaded: cfg={self.pose_config}, ckpt={self.weights}")
        except Exception as e:
            print(f"[CatPoseEstimator] init_model failed, use dummy fallback. reason={e}")
            self.model = None
            self.inference_topdown = None

    def infer_single(self, frame: np.ndarray, bbox: Tuple[float, float, float, float]) -> PoseResult:
        if self.model is None or self.inference_topdown is None:
            return self._infer_stub(bbox)

        x1, y1, x2, y2 = [float(v) for v in bbox]
        person_results = [{"bbox": [x1, y1, x2, y2]}]

        preds = None
        last_err = None
        # 兼容不同 mmpose 版本签名与输入格式
        attempts = [
            ("person_results_xyxy", lambda: self.inference_topdown(self.model, frame, [{"bbox": [x1, y1, x2, y2]}], bbox_format="xyxy")),
            ("person_results_xyxy_score", lambda: self.inference_topdown(self.model, frame, [{"bbox": [x1, y1, x2, y2, 1.0]}], bbox_format="xyxy")),
            ("bboxes_kw_xyxy", lambda: self.inference_topdown(self.model, frame, bboxes=np.array([[x1, y1, x2, y2]], dtype=np.float32), bbox_format="xyxy")),
            ("bboxes_kw_xywh", lambda: self.inference_topdown(self.model, frame, bboxes=np.array([[x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]], dtype=np.float32), bbox_format="xywh")),
        ]

        for name, fn in attempts:
            try:
                preds = fn()
                if preds is not None:
                    break
            except Exception as e:
                last_err = f"{name}: {repr(e)}"

        if preds is None:
            if not self._warned_runtime_error:
                print(
                    "[CatPoseEstimator] inference_topdown failed, fallback to dummy. "
                    f"last_reason={last_err}"
                )
                self._warned_runtime_error = True
            return self._infer_stub(bbox)

        if not preds:
            if not self._warned_runtime_error:
                print("[CatPoseEstimator] empty pose predictions, fallback to dummy")
                self._warned_runtime_error = True
            return self._infer_stub(bbox)

        first = preds[0]
        inst = getattr(first, "pred_instances", None)
        if inst is None or not hasattr(inst, "keypoints"):
            if not self._warned_runtime_error:
                print("[CatPoseEstimator] invalid pred_instances format, fallback to dummy")
                self._warned_runtime_error = True
            return self._infer_stub(bbox)

        kps = np.array(inst.keypoints[0], dtype=np.float32)
        if hasattr(inst, "keypoint_scores"):
            kps_score = np.array(inst.keypoint_scores[0], dtype=np.float32)
        else:
            kps_score = np.full((len(kps),), 0.5, dtype=np.float32)

        if kps.ndim != 2 or kps.shape[1] != 2:
            return self._infer_stub(bbox)

        if len(kps) != self.num_keypoints:
            if len(kps) > self.num_keypoints:
                kps = kps[: self.num_keypoints]
                kps_score = kps_score[: self.num_keypoints]
            else:
                pad_n = self.num_keypoints - len(kps)
                kps = np.concatenate([kps, np.tile(kps[-1], (pad_n, 1))], axis=0)
                kps_score = np.concatenate([kps_score, np.full((pad_n,), 0.01, dtype=np.float32)])

        return PoseResult(keypoints=kps, scores=kps_score)

    def _infer_stub(self, bbox: Tuple[float, float, float, float]) -> PoseResult:
        x1, y1, x2, y2 = bbox
        w = max(1.0, x2 - x1)
        h = max(1.0, y2 - y1)

        template = np.array(
            [
                [0.50, 0.12],
                [0.42, 0.11],
                [0.58, 0.11],
                [0.35, 0.13],
                [0.65, 0.13],
                [0.35, 0.55],
                [0.65, 0.55],
                [0.35, 0.88],
                [0.65, 0.88],
                [0.50, 0.30],
                [0.50, 0.50],
                [0.50, 0.70],
                [0.52, 0.82],
                [0.55, 0.94],
                [0.40, 0.36],
                [0.60, 0.36],
                [0.50, 0.76],
            ],
            dtype=np.float32,
        )

        if self.num_keypoints != len(template):
            if self.num_keypoints < len(template):
                template = template[: self.num_keypoints]
            else:
                pad = np.tile(template[-1], (self.num_keypoints - len(template), 1))
                template = np.concatenate([template, pad], axis=0)

        kps = np.empty((self.num_keypoints, 2), dtype=np.float32)
        kps[:, 0] = x1 + template[:, 0] * w
        kps[:, 1] = y1 + template[:, 1] * h
        scores = np.full((self.num_keypoints,), 0.5, dtype=np.float32)
        return PoseResult(keypoints=kps, scores=scores)
