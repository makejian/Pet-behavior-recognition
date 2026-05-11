from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.cat_pose_pipeline import CatPoseVideoPipeline, PipelineConfig

PRETRAINED_DEMO_KEYPOINTS = [
    "L_Eye",
    "R_Eye",
    "Nose",
    "Neck",
    "Root of tail",
    "L_Shoulder",
    "L_Elbow",
    "L_F_Paw",
    "R_Shoulder",
    "R_Elbow",
    "R_F_Paw",
    "L_Hip",
    "L_Knee",
    "L_B_Paw",
    "R_Hip",
    "R_Knee",
    "R_B_Paw",
]
PRETRAINED_DEMO_EDGES = [
    (0, 1),
    (0, 2),
    (1, 2),
    (2, 3),
    (3, 4),
    (3, 5),
    (5, 6),
    (6, 7),
    (3, 8),
    (8, 9),
    (9, 10),
    (4, 11),
    (11, 12),
    (12, 13),
    (4, 14),
    (14, 15),
    (15, 16),
]


def _select_best_checkpoint(path_value: str) -> str:
    path = Path(path_value)
    if path.is_file():
        return str(path)

    search_dir = path if path.is_dir() else path.parent
    if search_dir.exists() and search_dir.is_dir():
        candidates = sorted(
            [p for p in search_dir.glob("best*.pth") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return str(candidates[0])
    return str(path)


def _cfg_get(cfg: dict, top_key: str, nested_keys: tuple[str, ...], default):
    if top_key in cfg:
        return cfg[top_key]
    cur = cfg
    for key in nested_keys:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _apply_mode_overrides(cfg: dict, mode: str, pose_config_path: str = "") -> tuple[list[str], list[tuple[int, int]], float]:
    if mode == "pretrained_demo":
        keypoints = PRETRAINED_DEMO_KEYPOINTS
        edges = PRETRAINED_DEMO_EDGES
        conf = float(
            _cfg_get(cfg, "keypoint_conf_threshold", ("pipeline", "keypoint_conf_threshold"), 0.45)
        )
        return keypoints, edges, conf

    # cat27_finetune: 优先从训练生成的 mmpose config 读取 metainfo，避免 yaml 人工顺序错位
    loaded = False
    keypoints: list[str] = []
    edges: list[tuple[int, int]] = []
    if pose_config_path:
        try:
            from mmengine.config import Config

            pcfg = Config.fromfile(pose_config_path)
            meta = pcfg.get("metainfo", {})
            kinfo = meta.get("keypoint_info", {})
            if isinstance(kinfo, dict) and len(kinfo) > 0:
                keypoints = [v["name"] for _, v in sorted(kinfo.items(), key=lambda kv: int(kv[0]))]

            sinfo = meta.get("skeleton_info", {})
            if isinstance(sinfo, dict) and len(sinfo) > 0 and keypoints:
                name_to_idx = {n: i for i, n in enumerate(keypoints)}
                tmp_edges: list[tuple[int, int]] = []
                for _, v in sorted(sinfo.items(), key=lambda kv: int(kv[0])):
                    a_name, b_name = v["link"]
                    if a_name in name_to_idx and b_name in name_to_idx:
                        tmp_edges.append((name_to_idx[a_name], name_to_idx[b_name]))
                if tmp_edges:
                    edges = tmp_edges
                    loaded = True
        except Exception:
            loaded = False

    if not loaded:
        skeleton = cfg.get("skeleton", {})
        keypoints = skeleton.get("keypoints", cfg.get("keypoint_names", []))
        edges = [tuple(e) for e in skeleton.get("edges", cfg.get("skeleton", []))]

    conf = float(
        _cfg_get(cfg, "keypoint_conf_threshold", ("pipeline", "keypoint_conf_threshold"), 0.45)
    )
    return keypoints, edges, conf


def load_config(config_path: str, mode: str = "cat27_finetune") -> PipelineConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    pipeline_cfg = cfg.get("pipeline", {})
    video_cfg = cfg.get("video", {})
    models_cfg = cfg.get("models", {})
    smoothing_cfg = cfg.get("smoothing", {})

    pose_weights = _cfg_get(cfg, "pose_checkpoint", ("models", "pose_weights"), "")
    pose_config = _cfg_get(cfg, "pose_config", ("models", "pose_config"), "")

    # 关键：pretrained_demo 模式强制使用 AP10K 17 点配置，避免 27 点配置+17点权重不匹配
    if mode == "pretrained_demo":
        pretrained_block = cfg.get("pretrained_demo", {})
        pose_config = pretrained_block.get(
            "pose_config",
            "pretrained/rtmpose/rtmpose-m_8xb64-210e_ap10k-256x256.py",
        )
        pose_weights = pretrained_block.get("pose_checkpoint", pose_weights)

    resolved_pose_weights = _select_best_checkpoint(str(pose_weights)) if pose_weights else ""

    keypoint_names, edges, conf_threshold = _apply_mode_overrides(cfg, mode, str(pose_config))

    return PipelineConfig(
        keypoint_names=keypoint_names,
        edges=edges,
        draw_confidence=bool(pipeline_cfg.get("draw_confidence", True)),
        draw_bbox=bool(pipeline_cfg.get("draw_bbox", True)),
        draw_bbox_score=bool(pipeline_cfg.get("draw_bbox_score", True)),
        draw_track_id=bool(pipeline_cfg.get("draw_track_id", True)),
        draw_behavior=bool(pipeline_cfg.get("draw_behavior", True)),
        save_json=bool(pipeline_cfg.get("save_json", True)),
        track_iou_threshold=float(pipeline_cfg.get("track_iou_threshold", 0.3)),
        tracker_max_missed=int(pipeline_cfg.get("tracker_max_missed", 30)),
        tracker_advanced_mode=str(pipeline_cfg.get("tracker_advanced_mode", "bytetrack")),
        track_high_thresh=float(pipeline_cfg.get("track_high_thresh", 0.5)),
        track_low_thresh=float(pipeline_cfg.get("track_low_thresh", 0.1)),
        new_track_thresh=float(pipeline_cfg.get("new_track_thresh", 0.6)),
        keypoint_conf_threshold=conf_threshold,
        output_fps=video_cfg.get("output_fps"),
        point_radius=int(video_cfg.get("point_radius", 4)),
        line_thickness=int(video_cfg.get("line_thickness", 2)),
        detector_type=str(_cfg_get(cfg, "detector_type", ("models", "detector_type"), "ultralytics")),
        detector_weights=str(
            _cfg_get(cfg, "detector_model_path", ("models", "detector_weights"), "")
        ),
        detector_score_threshold=float(
            _cfg_get(cfg, "detector_conf", ("pipeline", "detector_score_threshold"), 0.5)
        ),
        max_detections=max(1, int(pipeline_cfg.get("max_detections", 10))),
        pose_type=str(_cfg_get(cfg, "pose_type", ("models", "pose_type"), "mmpose")),
        pose_weights=resolved_pose_weights,
        pose_config=str(pose_config),
        device=str(_cfg_get(cfg, "device", ("models", "device"), "cpu")),
        behavior_window_size=int(
            _cfg_get(cfg, "behavior_window_size", ("pipeline", "behavior_window_size"), 10)
        ),
        one_euro_min_cutoff=float(smoothing_cfg.get("one_euro", {}).get("min_cutoff", 1.0)),
        one_euro_beta=float(smoothing_cfg.get("one_euro", {}).get("beta", 0.01)),
        one_euro_d_cutoff=float(smoothing_cfg.get("one_euro", {}).get("d_cutoff", 1.0)),
        max_interp_gap=int(smoothing_cfg.get("max_interp_gap", 5)),
        bone_constraint_enabled=bool(smoothing_cfg.get("bone_constraint", {}).get("enabled", True)),
        bone_tolerance_ratio=float(smoothing_cfg.get("bone_constraint", {}).get("tolerance_ratio", 0.25)),
        pose_bbox_expand_ratio=float(pipeline_cfg.get("pose_bbox_expand_ratio", 1.15)),
        max_keypoint_jump_ratio=float(smoothing_cfg.get("max_keypoint_jump_ratio", 0.20)),
        behavior_debounce_frames=int(pipeline_cfg.get("behavior_debounce_frames", 5)),
        behavior_min_confidence=float(pipeline_cfg.get("behavior_min_confidence", 0.55)),
        behavior_vote_window=int(pipeline_cfg.get("behavior_vote_window", 8)),
        track_dedup_iou=float(pipeline_cfg.get("track_dedup_iou", 0.75)),
    )


def _is_video_file(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Cat behavior + pose video pipeline")
    parser.add_argument("--config", default="src/config/default.yaml", help="Path to yaml config")
    parser.add_argument(
        "--mode",
        default="cat27_finetune",
        choices=["pretrained_demo", "cat27_finetune"],
        help="pretrained_demo uses 17-keypoint AP10K style display; cat27_finetune uses your schema",
    )
    parser.add_argument("--input", default=None, help="Input video file path OR folder path")
    parser.add_argument("--output", default=None, help="Output video file path OR folder path")
    parser.add_argument("--output_json", default=None, help="Optional explicit json output path")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg_raw = yaml.safe_load(f)

    io_cfg = cfg_raw.get("io", {})
    resolved_input = args.input or cfg_raw.get("input_video") or io_cfg.get("input_video", "input")
    resolved_output = args.output or cfg_raw.get("output_video") or io_cfg.get("output_video", "output")
    resolved_output_json = args.output_json or cfg_raw.get("output_json") or io_cfg.get("output_json", "")

    input_path = Path(resolved_input)
    output_path = Path(resolved_output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input path not found: {input_path}")

    config = load_config(args.config, mode=args.mode)
    pipeline = CatPoseVideoPipeline(config)

    if input_path.is_file():
        if output_path.suffix:
            output_file = output_path
        else:
            output_path.mkdir(parents=True, exist_ok=True)
            output_file = output_path / f"{input_path.stem}_behavior_pose{input_path.suffix}"

        json_file = resolved_output_json if resolved_output_json else None
        pipeline.run(str(input_path), str(output_file), output_json=json_file)
        print(f"Done: {output_file}")
        print(f"JSON: {Path(json_file) if json_file else output_file.with_suffix('.json')}")
        return

    videos = sorted([p for p in input_path.rglob("*") if p.is_file() and _is_video_file(p)])
    if not videos:
        raise FileNotFoundError(f"No video files found in folder: {input_path}")

    output_path.mkdir(parents=True, exist_ok=True)
    for video in videos:
        out_file = output_path / f"{video.stem}_behavior_pose{video.suffix}"
        print(f"Processing: {video} -> {out_file}")
        pipeline.run(str(video), str(out_file))

    print(f"Batch done. Output folder: {output_path}")


if __name__ == "__main__":
    main()
