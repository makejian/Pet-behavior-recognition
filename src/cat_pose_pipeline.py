from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
from tqdm import tqdm

from .behavior import BehaviorRecognizer
from .detector import CatDetector
from .pose_estimator import CatPoseEstimator
from .render import draw_pose
from .smoothing import OneEuroFilter, TemporalStabilizer, TrackState
from .tracker import CatMultiTracker
from .utils import clip_bbox, compute_iou, save_json


@dataclass
class PipelineConfig:
    keypoint_names: List[str]
    edges: List[Tuple[int, int]]
    draw_confidence: bool
    draw_bbox: bool
    draw_bbox_score: bool
    draw_track_id: bool
    draw_behavior: bool
    save_json: bool
    track_iou_threshold: float
    tracker_max_missed: int
    tracker_advanced_mode: str
    track_high_thresh: float
    track_low_thresh: float
    new_track_thresh: float
    keypoint_conf_threshold: float
    output_fps: float | None
    point_radius: int
    line_thickness: int
    detector_type: str
    detector_weights: str
    detector_score_threshold: float
    max_detections: int
    pose_type: str
    pose_weights: str
    pose_config: str
    device: str
    behavior_window_size: int
    one_euro_min_cutoff: float
    one_euro_beta: float
    one_euro_d_cutoff: float
    max_interp_gap: int
    bone_constraint_enabled: bool
    bone_tolerance_ratio: float
    pose_bbox_expand_ratio: float
    max_keypoint_jump_ratio: float
    behavior_debounce_frames: int
    behavior_min_confidence: float
    behavior_vote_window: int
    track_dedup_iou: float


class CatPoseVideoPipeline:
    def __init__(self, config: PipelineConfig):
        self.cfg = config
        self.detector = CatDetector(
            config.detector_type,
            config.detector_weights,
            score_threshold=config.detector_score_threshold,
            max_detections=config.max_detections,
            device=config.device,
        )
        self.pose_estimator = CatPoseEstimator(
            config.pose_type,
            config.pose_weights,
            num_keypoints=len(config.keypoint_names),
            pose_config=config.pose_config,
            device=config.device,
        )
        self.tracker = CatMultiTracker(
            iou_thres=config.track_iou_threshold,
            max_missed=config.tracker_max_missed,
            advanced_mode=config.tracker_advanced_mode,
            track_high_thresh=config.track_high_thresh,
            track_low_thresh=config.track_low_thresh,
            new_track_thresh=config.new_track_thresh,
        )
        self.behavior = BehaviorRecognizer(
            window_size=config.behavior_window_size,
            debounce_frames=config.behavior_debounce_frames,
            min_confidence=config.behavior_min_confidence,
            vote_window=config.behavior_vote_window,
        )
        self.stabilizer = TemporalStabilizer(
            edges=config.edges,
            min_cutoff=config.one_euro_min_cutoff,
            beta=config.one_euro_beta,
            d_cutoff=config.one_euro_d_cutoff,
            conf_threshold=config.keypoint_conf_threshold,
            max_interp_gap=config.max_interp_gap,
            bone_constraint_enabled=config.bone_constraint_enabled,
            bone_tolerance_ratio=config.bone_tolerance_ratio,
            max_keypoint_jump_ratio=config.max_keypoint_jump_ratio,
        )
        self.tracks: Dict[int, TrackState] = {}
        self.stats = {
            "track_frames": {},
            "track_switches": 0,
            "prev_track_labels": {},
            "behavior_counts": Counter(),
            "unknown_count": 0,
            "total_instances": 0,
        }

    def reset_tracks(self) -> None:
        self.tracks = {}

    def process_frame(self, frame, frame_idx: int, fps: float):
        h, w = frame.shape[:2]
        detections = self.detector.infer(frame)
        det_dicts = [
            {"bbox": list(det.bbox), "score": det.score, "class_name": det.class_name}
            for det in detections
        ]
        tracked = self.tracker.update(det_dicts, frame=frame)
        tracked = self._deduplicate_tracks(tracked)

        vis_frame = frame.copy()
        frame_instances = []

        for item in tracked:
            tid = int(item["track_id"])
            bbox_list = clip_bbox([float(x) for x in item["bbox"]], w, h)
            bbox = tuple(bbox_list)
            det_score = float(item.get("score", 0.0))

            pose_bbox = self._expand_bbox(bbox, w, h, self.cfg.pose_bbox_expand_ratio)

            if tid not in self.tracks:
                self.tracks[tid] = TrackState(
                    track_id=tid,
                    last_bbox=bbox,
                    filter_obj=OneEuroFilter(
                        min_cutoff=self.cfg.one_euro_min_cutoff,
                        beta=self.cfg.one_euro_beta,
                        d_cutoff=self.cfg.one_euro_d_cutoff,
                    ),
                )
            self.tracks[tid].last_bbox = bbox

            pose = self.pose_estimator.infer_single(frame, pose_bbox)
            stable_kp = self.stabilizer.stabilize(
                track=self.tracks[tid],
                keypoints=pose.keypoints.copy(),
                scores=pose.scores,
                frame_idx=frame_idx,
                fps=fps,
            )

            behavior, behavior_conf = self.behavior.predict(
                track_id=tid,
                bbox=list(bbox),
                keypoints=stable_kp,
                frame_idx=frame_idx,
            )

            vis_frame = draw_pose(
                vis_frame,
                stable_kp,
                pose.scores,
                self.cfg.edges,
                point_radius=self.cfg.point_radius,
                line_thickness=self.cfg.line_thickness,
                conf_threshold=self.cfg.keypoint_conf_threshold,
                draw_confidence=self.cfg.draw_confidence,
            )

            if self.cfg.draw_bbox:
                x1, y1, x2, y2 = [int(v) for v in bbox]
                cv2.rectangle(vis_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                tags = []
                if self.cfg.draw_track_id:
                    tags.append(f"cat_id:{tid}")
                if self.cfg.draw_bbox_score:
                    tags.append(f"det:{det_score:.2f}")
                if self.cfg.draw_behavior:
                    tags.append(f"{behavior}:{behavior_conf:.2f}")

                if tags:
                    label = " | ".join(tags)
                    ty = max(15, y1 - 6)
                    cv2.putText(
                        vis_frame,
                        label,
                        (x1, ty),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

            prev = self.stats["prev_track_labels"].get(tid)
            if prev is not None and prev != behavior:
                self.stats["track_switches"] += 1
            self.stats["prev_track_labels"][tid] = behavior
            self.stats["track_frames"][tid] = self.stats["track_frames"].get(tid, 0) + 1
            self.stats["behavior_counts"][behavior] += 1
            self.stats["total_instances"] += 1
            if behavior == "unknown":
                self.stats["unknown_count"] += 1

            frame_instances.append(
                {
                    "cat_id": tid,
                    "bbox": [float(x) for x in bbox],
                    "pose_score": float(pose.scores.mean()) if len(pose.scores) else 0.0,
                    "keypoints": [
                        [float(stable_kp[i][0]), float(stable_kp[i][1]), float(pose.scores[i])]
                        for i in range(len(stable_kp))
                    ],
                    "behavior": behavior,
                    "behavior_confidence": float(behavior_conf),
                }
            )

        return vis_frame, frame_instances

    def _deduplicate_tracks(self, tracked: List[dict]) -> List[dict]:
        if len(tracked) <= 1:
            return tracked

        dedup_iou = float(getattr(self.cfg, "track_dedup_iou", 0.75))
        ordered = sorted(tracked, key=lambda x: float(x.get("score", 0.0)), reverse=True)
        kept: List[dict] = []

        for cand in ordered:
            cb = [float(v) for v in cand["bbox"]]
            is_dup = False
            for k in kept:
                kb = [float(v) for v in k["bbox"]]
                if compute_iou(cb, kb) >= dedup_iou:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(cand)

        kept = sorted(kept, key=lambda x: int(x.get("track_id", 0)))
        return kept

    @staticmethod
    def _expand_bbox(
        bbox: Tuple[float, float, float, float],
        frame_w: int,
        frame_h: int,
        expand_ratio: float,
    ) -> Tuple[float, float, float, float]:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if expand_ratio <= 1.0:
            return x1, y1, x2, y2

        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        w = max(1.0, (x2 - x1) * expand_ratio)
        h = max(1.0, (y2 - y1) * expand_ratio)

        nx1 = max(0.0, cx - 0.5 * w)
        ny1 = max(0.0, cy - 0.5 * h)
        nx2 = min(float(frame_w - 1), cx + 0.5 * w)
        ny2 = min(float(frame_h - 1), cy + 0.5 * h)
        return nx1, ny1, nx2, ny2

    def run(self, input_video: str, output_video: str, output_json: str | None = None) -> None:
        input_path = Path(input_video)
        output_path = Path(output_video)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(input_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {input_video}")

        in_fps = cap.get(cv2.CAP_PROP_FPS)
        fps = self.cfg.output_fps if self.cfg.output_fps else in_fps
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Failed to open VideoWriter with codec 'mp4v'.")

        self.reset_tracks()
        self.stats = {
            "track_frames": {},
            "track_switches": 0,
            "prev_track_labels": {},
            "behavior_counts": Counter(),
            "unknown_count": 0,
            "total_instances": 0,
        }
        json_records: List[dict] = []

        pbar = tqdm(total=frame_count if frame_count > 0 else None, desc="Processing")
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            vis_frame, frame_instances = self.process_frame(frame, frame_idx=frame_idx, fps=fps)
            writer.write(vis_frame)

            if self.cfg.save_json:
                json_records.append({"frame_index": frame_idx, "cats": frame_instances})

            frame_idx += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        writer.release()

        total_instances = max(1, int(self.stats["total_instances"]))
        unknown_ratio = float(self.stats["unknown_count"]) / float(total_instances)
        behavior_dist = {
            k: round(v / float(total_instances), 4) for k, v in self.stats["behavior_counts"].items()
        }
        print(
            "[Stage2Stats] "
            f"instances={self.stats['total_instances']} "
            f"tracks={len(self.stats['track_frames'])} "
            f"behavior_switches={self.stats['track_switches']} "
            f"unknown_ratio={unknown_ratio:.3f} "
            f"behavior_dist={behavior_dist}"
        )

        if self.cfg.save_json:
            json_path = Path(output_json) if output_json else output_path.with_suffix(".json")
            save_json(
                json_path,
                {
                    "meta": {
                        "input_video": str(input_path),
                        "fps": fps,
                        "frame_width": width,
                        "frame_height": height,
                        "total_frames": frame_idx,
                        "keypoint_names": self.cfg.keypoint_names,
                        "skeleton": self.cfg.edges,
                        "stage2_stats": {
                            "total_instances": int(self.stats["total_instances"]),
                            "track_count": int(len(self.stats["track_frames"])),
                            "behavior_switches": int(self.stats["track_switches"]),
                            "unknown_ratio": unknown_ratio,
                            "behavior_distribution": behavior_dist,
                        },
                    },
                    "frames": json_records,
                },
            )
