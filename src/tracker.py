from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from .utils import compute_iou


@dataclass
class TrackItem:
    track_id: int
    bbox: List[float]
    score: float
    missed: int = 0


class CatMultiTracker:
    """IoU fallback + BYTE-like two-stage association tracker.

    - advanced_mode="none": 纯 IoU 贪心匹配
    - advanced_mode="bytetrack": 高低分两阶段匹配（BYTE思想简化版）
    """

    def __init__(
        self,
        iou_thres: float = 0.3,
        max_missed: int = 30,
        advanced_mode: str = "none",
        track_high_thresh: float = 0.5,
        track_low_thresh: float = 0.1,
        new_track_thresh: float = 0.6,
    ):
        self.iou_thres = iou_thres
        self.max_missed = max_missed
        self.advanced_mode = advanced_mode
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh

        self._next_id = 0
        self._tracks: Dict[int, TrackItem] = {}

    def update(self, detections: List[dict], frame: Optional[np.ndarray] = None) -> List[dict]:
        _ = frame
        if self.advanced_mode == "bytetrack":
            return self._bytetrack_update(detections)
        return self._fallback_update(detections)

    def _match_tracks(self, track_ids: List[int], detections: List[dict], iou_thres: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not track_ids or not detections:
            return [], list(range(len(track_ids))), list(range(len(detections)))

        cost = np.ones((len(track_ids), len(detections)), dtype=np.float32)
        for r, tid in enumerate(track_ids):
            tb = self._tracks[tid].bbox
            for c, det in enumerate(detections):
                iou = compute_iou(tb, [float(v) for v in det["bbox"]])
                cost[r, c] = 1.0 - float(iou)

        rows, cols = linear_sum_assignment(cost)
        matches: List[Tuple[int, int]] = []
        used_r = set()
        used_c = set()
        for r, c in zip(rows.tolist(), cols.tolist()):
            iou = 1.0 - float(cost[r, c])
            if iou >= iou_thres:
                matches.append((r, c))
                used_r.add(r)
                used_c.add(c)

        unmatched_tracks = [i for i in range(len(track_ids)) if i not in used_r]
        unmatched_dets = [i for i in range(len(detections)) if i not in used_c]
        return matches, unmatched_tracks, unmatched_dets

    def _apply_match(self, track_ids: List[int], dets: List[dict], matches: List[Tuple[int, int]], results: Dict[int, dict]) -> None:
        for tr_idx, det_idx in matches:
            tid = track_ids[tr_idx]
            det = dets[det_idx]
            bbox = [float(v) for v in det["bbox"]]
            score = float(det.get("score", 0.0))
            tr = self._tracks[tid]
            tr.bbox = bbox
            tr.score = score
            tr.missed = 0
            results[tid] = {"track_id": tid, "bbox": bbox, "score": score}

    def _bytetrack_update(self, detections: List[dict]) -> List[dict]:
        for t in self._tracks.values():
            t.missed += 1

        # 1) 分高低分框
        high = [d for d in detections if float(d.get("score", 0.0)) >= self.track_high_thresh]
        low = [
            d
            for d in detections
            if self.track_low_thresh <= float(d.get("score", 0.0)) < self.track_high_thresh
        ]

        results: Dict[int, dict] = {}
        all_track_ids = list(self._tracks.keys())

        # 2) 先用高分框匹配全部存活轨迹
        m1, um_tracks_1, um_high = self._match_tracks(all_track_ids, high, self.iou_thres)
        self._apply_match(all_track_ids, high, m1, results)

        # 3) 未匹配轨迹再用低分框补匹配
        remaining_track_ids = [all_track_ids[i] for i in um_tracks_1]
        m2, um_tracks_2, _ = self._match_tracks(remaining_track_ids, low, self.iou_thres)
        self._apply_match(remaining_track_ids, low, m2, results)

        # 4) 高分未匹配检测开新轨迹
        for hi_idx in um_high:
            det = high[hi_idx]
            score = float(det.get("score", 0.0))
            if score < self.new_track_thresh:
                continue
            tid = self._next_id
            self._next_id += 1
            bbox = [float(v) for v in det["bbox"]]
            self._tracks[tid] = TrackItem(track_id=tid, bbox=bbox, score=score, missed=0)
            results[tid] = {"track_id": tid, "bbox": bbox, "score": score}

        # 5) 清理丢失过久轨迹
        self._tracks = {tid: tr for tid, tr in self._tracks.items() if tr.missed <= self.max_missed}

        # 输出稳定排序
        ordered = [results[tid] for tid in sorted(results.keys())]
        return ordered

    def _fallback_update(self, detections: List[dict]) -> List[dict]:
        for t in self._tracks.values():
            t.missed += 1

        results: List[dict] = []
        used_track_ids = set()

        for det in detections:
            bbox = [float(v) for v in det["bbox"]]
            score = float(det.get("score", 0.0))

            best_id = None
            best_iou = 0.0
            for tid, tr in self._tracks.items():
                if tid in used_track_ids:
                    continue
                iou = compute_iou(tr.bbox, bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None and best_iou >= self.iou_thres:
                tr = self._tracks[best_id]
                tr.bbox = bbox
                tr.score = score
                tr.missed = 0
                track_id = best_id
            else:
                track_id = self._next_id
                self._next_id += 1
                self._tracks[track_id] = TrackItem(track_id=track_id, bbox=bbox, score=score, missed=0)

            used_track_ids.add(track_id)
            results.append({"track_id": track_id, "bbox": bbox, "score": score})

        self._tracks = {tid: tr for tid, tr in self._tracks.items() if tr.missed <= self.max_missed}
        return results
