from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional


def validate_coco_keypoint_json(path: Path, expected_num_keypoints: int) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    categories = data.get("categories", [])
    if not categories:
        raise ValueError(f"No categories in {path}")

    cat = categories[0]
    kps = cat.get("keypoints", [])
    if len(kps) != expected_num_keypoints:
        raise ValueError(
            f"Keypoint count mismatch in {path}: got {len(kps)} expected {expected_num_keypoints}"
        )

    anns = data.get("annotations", [])
    if not anns:
        raise ValueError(f"No annotations in {path}")

    for ann in anns[:200]:
        arr = ann.get("keypoints", [])
        if len(arr) != expected_num_keypoints * 3:
            raise ValueError(
                f"Invalid annotation keypoint length: got {len(arr)} expected {expected_num_keypoints * 3}"
            )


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

        epoch_candidates = sorted(
            [p for p in search_dir.glob("epoch_*.pth") if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if epoch_candidates:
            return str(epoch_candidates[0])

    return str(path)


def _pick_stage1_output_ckpt(stage1_work_dir: Path) -> Optional[str]:
    best = _select_best_checkpoint(str(stage1_work_dir))
    best_path = Path(best)
    if best_path.exists() and best_path.is_file():
        return str(best_path)

    latest = stage1_work_dir / "latest.pth"
    if latest.exists() and latest.is_file():
        return str(latest)

    return None


def _ensure_pretrained_rtmpose(
    pretrained_arg: str,
    auto_download: bool,
    model_alias: str,
    download_dir: Path,
) -> str:
    """Resolve pretrained checkpoint path.

    Priority:
    1) user provided --pretrained file/dir
    2) auto download via `python -m mim download mmpose --config <alias>`
    3) fallback direct URL download for known RTMPose aliases
    """
    if pretrained_arg:
        resolved = _select_best_checkpoint(pretrained_arg)
        p = Path(resolved)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Pretrained checkpoint not found: {resolved}")
        return str(p)

    if not auto_download:
        return ""

    download_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mim",
        "download",
        "mmpose",
        "--config",
        model_alias,
        "--dest",
        str(download_dir),
    ]
    print("Auto downloading RTMPose pretrained checkpoint...")
    print("Command:", " ".join(cmd))

    try:
        import subprocess

        subprocess.run(cmd, check=True)
    except Exception as e:
        print(f"mim download failed: {e}")

    resolved = _select_best_checkpoint(str(download_dir))
    p = Path(resolved)
    if p.exists() and p.is_file():
        return str(p)

    # Fallback direct download for common RTMPose AP10K model
    alias_to_url = {
        "rtmpose-m_8xb64-210e_ap10k-256x256": "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.pth"
    }
    if model_alias in alias_to_url:
        import urllib.request

        url = alias_to_url[model_alias]
        target_file = download_dir / Path(url).name
        print(f"Fallback downloading pretrained from: {url}")
        urllib.request.urlretrieve(url, target_file)

        if target_file.exists() and target_file.is_file():
            return str(target_file)

    raise FileNotFoundError(
        f"Download finished but no checkpoint found in: {download_dir}"
    )


def write_mmpose_config(
    output_path: Path,
    train_json: Path,
    val_json: Path,
    data_root: Path,
    keypoints: list[str],
    skeleton: list[list[int]],
    base_config: str,
    max_epochs: int,
    lr: float,
    freeze_backbone: bool,
    load_from: str = "",
    val_interval: int = 2,
    use_albumentations: bool = False,
    batch_size: int = 16,
    num_workers: int = 2,
    persistent_workers: bool = False,
) -> None:
    keypoint_info = "\n".join(
        [
            f"        {i}: dict(name='{name}', id={i}, color=[255, 128, 0], type=''),"
            for i, name in enumerate(keypoints)
        ]
    )
    skeleton_info = "\n".join(
        [
            f"        {i}: dict(link=('{keypoints[a]}', '{keypoints[b]}'), id={i}, color=[0, 255, 0]),"
            for i, (a, b) in enumerate(skeleton)
        ]
    )

    load_from_cfg = f"load_from = '{Path(load_from).as_posix()}'\n" if load_from else ""

    if freeze_backbone:
        paramwise_cfg = "paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.0, decay_mult=0.0)})"
    else:
        paramwise_cfg = "paramwise_cfg=None"

    albumentation_block = """
    dict(
        type='Albumentation',
        transforms=[
            dict(type='Blur', p=0.1),
            dict(type='MedianBlur', p=0.1),
            dict(
                type='CoarseDropout',
                max_holes=1,
                max_height=0.4,
                max_width=0.4,
                min_holes=1,
                min_height=0.2,
                min_width=0.2,
                p=0.5),
        ]),
    """ if use_albumentations else ""

    cfg = f'''
_base_ = ['{base_config}']

default_scope = 'mmpose'
custom_imports = dict(imports=['mmpose'], allow_failed_imports=False)

max_epochs = {max_epochs}
train_cfg = dict(max_epochs=max_epochs, val_interval={val_interval})

{load_from_cfg}
metainfo = dict(
    dataset_name='cat_pose_27',
    keypoint_info={{
{keypoint_info}
    }},
    skeleton_info={{
{skeleton_info}
    }},
    joint_weights={[1.0 for _ in keypoints]},
    sigmas={[0.03 for _ in keypoints]},
)

num_keypoints = {len(keypoints)}

model = dict(
    head=dict(out_channels=num_keypoints),
    test_cfg=dict(flip_test=False)
)

visualizer = dict(type='Visualizer', vis_backends=[dict(type='LocalVisBackend')], name='visualizer')

optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr={lr}, weight_decay=0.0005),
    clip_grad=dict(max_norm=1.0, norm_type=2),
    {paramwise_cfg}
)

param_scheduler = [
    dict(type='LinearLR', start_factor=1.0e-5, by_epoch=True, begin=0, end=5),
    dict(type='CosineAnnealingLR', eta_min={lr} * 0.01, begin=5, end=max_epochs, T_max=max_epochs - 5, by_epoch=True),
]

default_hooks = dict(
    checkpoint=dict(save_best='coco/AP', rule='greater', max_keep_ckpts=2)
)

# Override base pipelines to avoid hard dependency on albumentations
train_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='RandomFlip', direction='horizontal'),
    dict(type='RandomHalfBody'),
    dict(type='RandomBBoxTransform', scale_factor=[0.8, 1.2], rotate_factor=45),
    dict(type='TopdownAffine', input_size=(256, 256)),
    dict(type='GenerateTarget', encoder=dict(type='SimCCLabel', input_size=(256, 256), sigma=(5.66, 5.66), simcc_split_ratio=2.0, normalize=False, use_dark=False)),
    dict(type='PackPoseInputs')
]

val_pipeline = [
    dict(type='LoadImage'),
    dict(type='GetBBoxCenterScale'),
    dict(type='TopdownAffine', input_size=(256, 256)),
    dict(type='PackPoseInputs')
]

custom_hooks = []

train_dataloader = dict(
    batch_size={batch_size},
    num_workers={num_workers},
    persistent_workers={str(persistent_workers)},
    dataset=dict(
        type='CocoDataset',
        data_root='{data_root.as_posix()}',
        ann_file='{train_json.resolve().as_posix()}',
        data_prefix=dict(img='train/images/'),
        metainfo=metainfo,
        pipeline=train_pipeline,
    ),
)

val_dataloader = dict(
    batch_size={batch_size},
    num_workers={num_workers},
    persistent_workers={str(persistent_workers)},
    dataset=dict(
        type='CocoDataset',
        data_root='{data_root.as_posix()}',
        ann_file='{val_json.resolve().as_posix()}',
        data_prefix=dict(img='val/images/'),
        metainfo=metainfo,
        pipeline=val_pipeline,
        test_mode=True,
    ),
)

test_dataloader = val_dataloader

val_evaluator = dict(type='CocoMetric', ann_file='{val_json.resolve().as_posix()}')
test_evaluator = val_evaluator
'''
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(cfg.strip() + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cat keypoint model with RTMPose pretrained + 2-stage fine-tuning")
    parser.add_argument("--dataset_root", default="data/splits", help="Root with train/val images")
    parser.add_argument("--ann_dir", default="data/annotations", help="Annotation directory")
    parser.add_argument("--skeleton_cfg", default="src/config/default.yaml")
    parser.add_argument(
        "--base_config",
        default="mmpose::animal_2d_keypoint/rtmpose/ap10k/rtmpose-m_8xb64-210e_ap10k-256x256.py",
        help="MMPose base config",
    )
    parser.add_argument(
        "--pretrained",
        default="",
        help="Optional checkpoint (.pth) or directory. If empty, auto-download RTMPose pretrained",
    )
    parser.add_argument(
        "--auto_download_pretrained",
        action="store_true",
        default=True,
        help="Auto-download RTMPose pretrained checkpoint if --pretrained is empty",
    )
    parser.add_argument(
        "--rtmpose_model_alias",
        default="rtmpose-m_8xb64-210e_ap10k-256x256",
        help="Model alias for `mim download mmpose --config <alias>`",
    )
    parser.add_argument(
        "--pretrained_dir",
        default="pretrained/rtmpose",
        help="Where to store downloaded pretrained checkpoints",
    )
    parser.add_argument("--stage1_epochs", type=int, default=15, help="Freeze-backbone warmup epochs")
    parser.add_argument("--stage2_epochs", type=int, default=80, help="Full fine-tuning epochs")
    parser.add_argument("--stage1_lr", type=float, default=1e-3)
    parser.add_argument("--stage2_lr", type=float, default=2e-4)
    parser.add_argument("--work_dir", default="runs/pose")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4, help="Train/val batch size")
    parser.add_argument("--num_workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument(
        "--persistent_workers",
        action="store_true",
        help="Enable persistent_workers in dataloader",
    )
    args = parser.parse_args()

    import yaml

    with open(args.skeleton_cfg, "r", encoding="utf-8") as f:
        skeleton_cfg = yaml.safe_load(f)

    keypoints = skeleton_cfg["skeleton"]["keypoints"]
    edges = skeleton_cfg["skeleton"]["edges"]

    train_json = Path(args.ann_dir) / "cat_keypoints_train.json"
    val_json = Path(args.ann_dir) / "cat_keypoints_val.json"

    if not train_json.exists() or not val_json.exists():
        raise FileNotFoundError("Missing COCO keypoint json: cat_keypoints_train.json / cat_keypoints_val.json")

    validate_coco_keypoint_json(train_json, len(keypoints))
    validate_coco_keypoint_json(val_json, len(keypoints))

    work_dir = Path(args.work_dir)
    stage1_work_dir = work_dir / "stage1_freeze"
    stage2_work_dir = work_dir / "stage2_finetune"
    stage1_work_dir.mkdir(parents=True, exist_ok=True)
    stage2_work_dir.mkdir(parents=True, exist_ok=True)

    stage1_cfg_path = stage1_work_dir / "cat_pose_stage1.py"
    stage2_cfg_path = stage2_work_dir / "cat_pose_stage2.py"

    pretrained_ckpt = _ensure_pretrained_rtmpose(
        pretrained_arg=args.pretrained,
        auto_download=args.auto_download_pretrained,
        model_alias=args.rtmpose_model_alias,
        download_dir=Path(args.pretrained_dir),
    )
    print(f"[Stage1] Using pretrained checkpoint: {pretrained_ckpt}")

    write_mmpose_config(
        output_path=stage1_cfg_path,
        train_json=train_json,
        val_json=val_json,
        data_root=Path(args.dataset_root),
        keypoints=keypoints,
        skeleton=edges,
        base_config=args.base_config,
        max_epochs=args.stage1_epochs,
        lr=args.stage1_lr,
        freeze_backbone=True,
        load_from=pretrained_ckpt,
        val_interval=2,
        batch_size=max(1, int(args.batch_size)),
        num_workers=max(0, int(args.num_workers)),
        persistent_workers=bool(args.persistent_workers),
    )

    print(f"Generated Stage1 config: {stage1_cfg_path}")

    try:
        from mmpose.utils import register_all_modules
    except Exception as e:
        raise RuntimeError(
            "mmpose is not importable in current environment. "
            "Please install mmpose/mmcv correctly before training."
        ) from e

    from mmengine.config import Config
    from mmengine.runner import Runner

    register_all_modules()

    cfg_stage1 = Config.fromfile(str(stage1_cfg_path))
    cfg_stage1.work_dir = str(stage1_work_dir)
    if args.device.lower() == "cpu":
        cfg_stage1.device = "cpu"

    print("Starting Stage1 training (freeze backbone)...")
    runner_stage1 = Runner.from_cfg(cfg_stage1)
    runner_stage1.train()

    stage1_ckpt = _pick_stage1_output_ckpt(stage1_work_dir)
    if stage1_ckpt is None:
        raise FileNotFoundError(
            f"Stage1 finished but no checkpoint found under: {stage1_work_dir}"
        )
    print(f"[Stage2] Fine-tune from Stage1 checkpoint: {stage1_ckpt}")

    write_mmpose_config(
        output_path=stage2_cfg_path,
        train_json=train_json,
        val_json=val_json,
        data_root=Path(args.dataset_root),
        keypoints=keypoints,
        skeleton=edges,
        base_config=args.base_config,
        max_epochs=args.stage2_epochs,
        lr=args.stage2_lr,
        freeze_backbone=False,
        load_from=stage1_ckpt,
        val_interval=2,
        batch_size=max(1, int(args.batch_size)),
        num_workers=max(0, int(args.num_workers)),
        persistent_workers=bool(args.persistent_workers),
    )

    print(f"Generated Stage2 config: {stage2_cfg_path}")
    print("Starting Stage2 training (unfreeze all)...")

    cfg_stage2 = Config.fromfile(str(stage2_cfg_path))
    cfg_stage2.work_dir = str(stage2_work_dir)
    if args.device.lower() == "cpu":
        cfg_stage2.device = "cpu"

    runner_stage2 = Runner.from_cfg(cfg_stage2)
    runner_stage2.train()

    final_best = _select_best_checkpoint(str(stage2_work_dir))
    print("Pose training finished.")
    print(f"Stage1 outputs: {stage1_work_dir}")
    print(f"Stage2 outputs: {stage2_work_dir}")
    print(f"Recommended checkpoint: {final_best}")


if __name__ == "__main__":
    main()
