from __future__ import annotations

import argparse
import json
from pathlib import Path


def coco_to_yolo_detection(coco_json: Path, images_dir: Path, labels_dir: Path) -> int:
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    images = {img["id"]: img for img in data["images"]}

    ann_map: dict[int, list[dict]] = {}
    for ann in data["annotations"]:
        ann_map.setdefault(ann["image_id"], []).append(ann)

    labels_dir.mkdir(parents=True, exist_ok=True)
    converted = 0

    for image_id, img_info in images.items():
        w = img_info["width"]
        h = img_info["height"]
        name = Path(img_info["file_name"]).stem

        lines = []
        for ann in ann_map.get(image_id, []):
            x, y, bw, bh = ann["bbox"]
            xc = (x + bw / 2) / w
            yc = (y + bh / 2) / h
            nw = bw / w
            nh = bh / h
            # one class: cat -> class id 0
            lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

        (labels_dir / f"{name}.txt").write_text("\n".join(lines), encoding="utf-8")
        converted += 1

    return converted


def write_yolo_dataset_yaml(output_yaml: Path, root: Path) -> None:
    content = f"""path: {root.as_posix()}
train: train/images
val: val/images
names:
  0: cat
"""
    output_yaml.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train cat detector from COCO bbox annotations")
    parser.add_argument("--dataset_root", default="data/splits", help="Root with train/val images")
    parser.add_argument("--ann_dir", default="data/annotations", help="Annotation directory")
    parser.add_argument("--base_model", default="yolov8n.pt", help="Ultralytics base model")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="cuda device id or cpu")
    args = parser.parse_args()

    root = Path(args.dataset_root)
    ann_dir = Path(args.ann_dir)

    train_json = ann_dir / "instances_cat_train.json"
    val_json = ann_dir / "instances_cat_val.json"

    if not train_json.exists() or not val_json.exists():
        raise FileNotFoundError("Missing COCO bbox json: instances_cat_train.json / instances_cat_val.json")

    train_labels = root / "train" / "labels"
    val_labels = root / "val" / "labels"

    n1 = coco_to_yolo_detection(train_json, root / "train" / "images", train_labels)
    n2 = coco_to_yolo_detection(val_json, root / "val" / "images", val_labels)

    yolo_yaml = root / "cat_detection.yaml"
    write_yolo_dataset_yaml(yolo_yaml, root)

    print(f"Converted labels: train={n1}, val={n2}")
    print(f"Dataset yaml: {yolo_yaml}")

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    model.train(
        data=str(yolo_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project="runs/detect",
        name="cat_detector",
        exist_ok=True,
    )

    print("Detector training finished. Use runs/detect/cat_detector/weights/best.pt")


if __name__ == "__main__":
    main()
