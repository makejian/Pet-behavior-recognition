from __future__ import annotations

from typing import Iterable, List, Tuple

import cv2
import numpy as np


def draw_pose(
    frame: np.ndarray,
    keypoints: np.ndarray,
    scores: np.ndarray,
    edges: Iterable[Tuple[int, int]],
    point_radius: int = 4,
    line_thickness: int = 2,
    conf_threshold: float = 0.2,
    draw_confidence: bool = True,
) -> np.ndarray:
    canvas = frame.copy()

    # Draw edges first
    for i, j in edges:
        if i >= len(keypoints) or j >= len(keypoints):
            continue
        if scores[i] < conf_threshold or scores[j] < conf_threshold:
            continue
        p1 = tuple(np.round(keypoints[i]).astype(int))
        p2 = tuple(np.round(keypoints[j]).astype(int))
        cv2.line(canvas, p1, p2, (0, 255, 255), line_thickness, cv2.LINE_AA)

    # Draw points
    for idx, (pt, sc) in enumerate(zip(keypoints, scores)):
        if sc < conf_threshold:
            continue
        x, y = np.round(pt).astype(int)
        cv2.circle(canvas, (x, y), point_radius, (0, 0, 255), -1, cv2.LINE_AA)
        if draw_confidence:
            cv2.putText(
                canvas,
                f"{idx}:{sc:.2f}",
                (x + 4, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

    return canvas
