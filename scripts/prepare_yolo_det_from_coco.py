from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build YOLO detection dataset from existing COCO keypoint annotations."
    )
    parser.add_argument("--train_json", default="data/annotations/cat_keypoints_train.json")
    parser.add_argument("--val_json", default="data/annotations/cat_keypoints_val.json")
    parser.add_argument("--train_images", default="data/splits/train/images")
    parser.add_argument("--val_images", default="data/splits/val/images")
    parser.add_argument("--out_root", default="data/det")
    parser.add_argument("--class_name", default="cat")
    parser.add_argument("--copy_images", action="store_true", help="Copy images to YOLO folder")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing labels/images in output folders",
    )
    return parser.parse_args()


def load_coco(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"COCO json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def yolo_box_from_coco(bbox_xywh: List[float], img_w: float, img_h: float) -> Tuple[float, float, float, float]:
    x, y, w, h = bbox_xywh
    cx = x + w / 2.0
    cy = y + h / 2.0

    # normalize
    cx /= max(img_w, 1e-6)
    cy /= max(img_h, 1e-6)
    w /= max(img_w, 1e-6)
    h /= max(img_h, 1e-6)

    # clamp [0, 1]
    cx = min(1.0, max(0.0, cx))
    cy = min(1.0, max(0.0, cy))
    w = min(1.0, max(0.0, w))
    h = min(1.0, max(0.0, h))
    return cx, cy, w, h


def build_split(
    coco: Dict,
    src_images_dir: Path,
    out_images_dir: Path,
    out_labels_dir: Path,
    copy_images: bool,
    overwrite: bool,
) -> Tuple[int, int, int]:
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    images = coco.get("images", [])
    anns = coco.get("annotations", [])

    img_map = {int(im["id"]): im for im in images}
    anns_by_img: Dict[int, List[Dict]] = {}
    for ann in anns:
        iid = int(ann["image_id"])
        anns_by_img.setdefault(iid, []).append(ann)

    done = 0
    missing_img = 0
    empty_ann = 0

    for iid, im in img_map.items():
        file_name = Path(im["file_name"]).name
        src_img = src_images_dir / file_name
        if not src_img.exists():
            missing_img += 1
            continue

        im_w = float(im.get("width", 0) or 0)
        im_h = float(im.get("height", 0) or 0)
        if im_w <= 0 or im_h <= 0:
            # fallback by skipping invalid sizes
            continue

        labels = anns_by_img.get(iid, [])
        out_label = out_labels_dir / f"{Path(file_name).stem}.txt"

        if out_label.exists() and not overwrite:
            done += 1
            continue

        lines: List[str] = []
        for ann in labels:
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            cx, cy, w, h = yolo_box_from_coco(bbox, im_w, im_h)
            # single-class cat => class id 0
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        out_label.write_text("\n".join(lines), encoding="utf-8")
        if len(lines) == 0:
            empty_ann += 1

        if copy_images:
            dst_img = out_images_dir / file_name
            if overwrite or not dst_img.exists():
                shutil.copy2(src_img, dst_img)

        done += 1

    return done, missing_img, empty_ann


def write_dataset_yaml(out_root: Path, class_name: str) -> Path:
    yaml_path = out_root / "cat_det.yaml"
    # keep path relative-friendly; Ultralytics accepts absolute path in yaml
    txt = (
        f"path: {out_root.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n\n"
        "names:\n"
        f"  0: {class_name}\n"
    )
    yaml_path.write_text(txt, encoding="utf-8")
    return yaml_path


def main() -> None:
    args = parse_args()

    train_json = Path(args.train_json)
    val_json = Path(args.val_json)
    train_images = Path(args.train_images)
    val_images = Path(args.val_images)
    out_root = Path(args.out_root)

    out_img_train = out_root / "images" / "train"
    out_img_val = out_root / "images" / "val"
    out_lbl_train = out_root / "labels" / "train"
    out_lbl_val = out_root / "labels" / "val"

    coco_train = load_coco(train_json)
    coco_val = load_coco(val_json)

    t_done, t_miss, t_empty = build_split(
        coco_train,
        train_images,
        out_img_train,
        out_lbl_train,
        copy_images=args.copy_images,
        overwrite=args.overwrite,
    )
    v_done, v_miss, v_empty = build_split(
        coco_val,
        val_images,
        out_img_val,
        out_lbl_val,
        copy_images=args.copy_images,
        overwrite=args.overwrite,
    )

    yaml_path = write_dataset_yaml(out_root, args.class_name)

    print("Done. YOLO detection dataset prepared.")
    print(f"train processed={t_done}, missing_images={t_miss}, empty_labels={t_empty}")
    print(f"val   processed={v_done}, missing_images={v_miss}, empty_labels={v_empty}")
    print(f"dataset yaml: {yaml_path}")

    if args.copy_images:
        print("Next: yolo detect train data=data/det/cat_det.yaml model=yolov8n.pt imgsz=640 epochs=100 batch=16 device=0")
    else:
        print("Note: labels are ready. Ensure YOLO images/train and images/val exist (copy or symlink).")


if __name__ == "__main__":
    main()
