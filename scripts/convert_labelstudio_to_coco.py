from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# 你给定的 27 点顺序（必须与训练配置一致）
CAT_27_KEYPOINTS = [
    "nose",
    "upper_jaw",
    "lower_jaw",
    "mouth_end_right",
    "mouth_end_left",
    "right_eye",
    "right_earbase",
    "right_earend",
    "left_eye",
    "left_earbase",
    "left_earend",
    "back_base",
    "back_middle",
    "tail_base",
    "tail_end",
    "front_left_thai",
    "front_left_knee",
    "front_left_paw",
    "front_right_thai",
    "front_right_knee",
    "front_right_paw",
    "back_left_paw",
    "back_left_thai",
    "back_left_knee",
    "back_right_thai",
    "back_right_knee",
    "back_right_paw",
]


@dataclass
class BBoxInstance:
    ls_id: str
    x: float
    y: float
    w: float
    h: float
    label: str = "cat"
    keypoints_xyv: Dict[str, Tuple[float, float, int]] = field(default_factory=dict)

    @property
    def area(self) -> float:
        return max(0.0, self.w) * max(0.0, self.h)

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert Label Studio export JSON to COCO keypoints JSON")
    parser.add_argument("--input_json", required=True, help="Path to Label Studio exported JSON")
    parser.add_argument("--output_json", required=True, help="Path to output COCO JSON")
    parser.add_argument("--images_root", default="", help="Optional root dir of images")
    parser.add_argument("--category_name", default="cat", help="COCO category name")
    parser.add_argument(
        "--bbox_from",
        default="bbox",
        help="Name of RectangleLabels control tag in Label Studio config (default: bbox)",
    )
    parser.add_argument(
        "--kpt_from",
        default="kpt",
        help="Name of KeyPointLabels control tag in Label Studio config (default: kpt)",
    )
    parser.add_argument(
        "--default_visibility",
        type=int,
        default=2,
        choices=[0, 1, 2],
        help="Visibility value for labeled keypoint (COCO v). Usually 2.",
    )
    return parser.parse_args()


def load_ls_tasks(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        if "tasks" in data and isinstance(data["tasks"], list):
            return data["tasks"]
        if "data" in data and isinstance(data["data"], list):
            return data["data"]
        raise ValueError("Unsupported Label Studio JSON format (dict).")
    if isinstance(data, list):
        return data
    raise ValueError("Unsupported Label Studio JSON format.")


def pick_annotation(task: Dict[str, Any]) -> Dict[str, Any]:
    anns = task.get("annotations") or []
    if anns:
        # 优先已完成标注
        for ann in anns:
            if ann.get("was_cancelled"):
                continue
            return ann
        return anns[0]

    preds = task.get("predictions") or []
    if preds:
        return preds[0]

    return {"result": []}


def extract_image_path(task: Dict[str, Any]) -> str:
    data_obj = task.get("data", {})
    for key in ["image", "img", "image_url", "imagePath"]:
        if key in data_obj and data_obj[key]:
            return str(data_obj[key])
    return f"task_{task.get('id', 'unknown')}.jpg"


def normalize_image_path(raw: str, images_root: Optional[Path]) -> str:
    """Convert Label Studio image path into COCO image file_name.

    Output rule (to avoid duplicated prefixes in training):
    - If images_root is provided and image is under it: return path relative to images_root
    - Otherwise: return basename only
    """
    path_str = raw

    # Handle Label Studio local-files prefix, e.g. /data/local-files/?d=...
    marker = "?d="
    if marker in path_str:
        path_str = path_str.split(marker, 1)[1]

    path_str = path_str.replace("\\", "/")
    p = Path(path_str)

    if images_root:
        root = images_root.resolve()

        if p.is_absolute():
            cand = p.resolve()
            try:
                rel = cand.relative_to(root)
                return rel.as_posix()
            except ValueError:
                return cand.name

        # relative input: if contains root folder parts, strip to relative tail
        joined = (root / p).resolve()
        if joined.exists():
            try:
                rel = joined.relative_to(root)
                return rel.as_posix()
            except ValueError:
                return joined.name

        return p.name

    return p.name


def parse_bbox_result(item: Dict[str, Any], image_w: int, image_h: int) -> Optional[BBoxInstance]:
    value = item.get("value", {})
    labels = value.get("rectanglelabels") or []
    if not labels:
        return None

    x_pct = float(value.get("x", 0.0))
    y_pct = float(value.get("y", 0.0))
    w_pct = float(value.get("width", 0.0))
    h_pct = float(value.get("height", 0.0))

    x = x_pct / 100.0 * image_w
    y = y_pct / 100.0 * image_h
    w = w_pct / 100.0 * image_w
    h = h_pct / 100.0 * image_h

    ls_id = str(item.get("id", ""))
    label = labels[0]

    return BBoxInstance(ls_id=ls_id, x=x, y=y, w=w, h=h, label=label)


def parse_kpt_result(item: Dict[str, Any], image_w: int, image_h: int) -> Tuple[Optional[str], Optional[Tuple[float, float]], Optional[str]]:
    value = item.get("value", {})
    labels = value.get("keypointlabels") or []
    if not labels:
        return None, None, None

    x_pct = float(value.get("x", 0.0))
    y_pct = float(value.get("y", 0.0))
    x = x_pct / 100.0 * image_w
    y = y_pct / 100.0 * image_h

    kp_name = labels[0]
    parent_id = item.get("parentID") or item.get("parentId") or item.get("parent_id")
    if parent_id is not None:
        parent_id = str(parent_id)

    return kp_name, (x, y), parent_id


def choose_bbox_for_point(instances: List[BBoxInstance], x: float, y: float) -> Optional[BBoxInstance]:
    # 优先包含该点的最小框
    candidates = [ins for ins in instances if ins.contains(x, y)]
    if candidates:
        candidates.sort(key=lambda z: z.area)
        return candidates[0]

    # 如果没有包含，则取中心点最近的框
    if not instances:
        return None

    def center_dist2(ins: BBoxInstance) -> float:
        cx = ins.x + ins.w / 2
        cy = ins.y + ins.h / 2
        return (cx - x) ** 2 + (cy - y) ** 2

    return min(instances, key=center_dist2)


def clamp_bbox(x: float, y: float, w: float, h: float, image_w: int, image_h: int) -> Tuple[float, float, float, float]:
    x = max(0.0, min(x, image_w - 1.0))
    y = max(0.0, min(y, image_h - 1.0))
    w = max(1.0, min(w, image_w - x))
    h = max(1.0, min(h, image_h - y))
    return x, y, w, h


def build_coco(tasks: List[Dict[str, Any]], args: argparse.Namespace) -> Dict[str, Any]:
    images_root = Path(args.images_root) if args.images_root else None

    coco: Dict[str, Any] = {
        "info": {"description": "Converted from Label Studio"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": args.category_name,
                "supercategory": "animal",
                "keypoints": CAT_27_KEYPOINTS,
                "skeleton": [],
            }
        ],
    }

    image_id = 1
    ann_id = 1

    for task in tasks:
        ann_obj = pick_annotation(task)
        results = ann_obj.get("result", []) if ann_obj else []

        # 拿图像尺寸，优先从 result 的 original_width/original_height 读
        image_w = None
        image_h = None
        for r in results:
            ow = r.get("original_width")
            oh = r.get("original_height")
            if ow and oh:
                image_w = int(ow)
                image_h = int(oh)
                break

        if image_w is None or image_h is None:
            # 没有尺寸信息时跳过
            print(f"[WARN] Task {task.get('id')} missing image size, skipped")
            continue

        raw_image = extract_image_path(task)
        file_name = normalize_image_path(raw_image, images_root)

        coco["images"].append(
            {
                "id": image_id,
                "file_name": file_name,
                "width": image_w,
                "height": image_h,
            }
        )

        # 先收集 bbox
        instances: List[BBoxInstance] = []
        id_map: Dict[str, BBoxInstance] = {}

        for r in results:
            if r.get("from_name") != args.bbox_from:
                continue
            if r.get("type") != "rectanglelabels":
                continue
            ins = parse_bbox_result(r, image_w, image_h)
            if ins is None:
                continue
            instances.append(ins)
            if ins.ls_id:
                id_map[ins.ls_id] = ins

        # 再把关键点挂到 bbox
        for r in results:
            if r.get("from_name") != args.kpt_from:
                continue
            if r.get("type") != "keypointlabels":
                continue

            kp_name, xy, parent_id = parse_kpt_result(r, image_w, image_h)
            if kp_name is None or xy is None:
                continue
            if kp_name not in CAT_27_KEYPOINTS:
                # 忽略非目标关键点标签
                continue

            target: Optional[BBoxInstance] = None
            if parent_id and parent_id in id_map:
                target = id_map[parent_id]
            else:
                target = choose_bbox_for_point(instances, xy[0], xy[1])

            if target is None:
                continue

            target.keypoints_xyv[kp_name] = (xy[0], xy[1], int(args.default_visibility))

        # 生成 COCO annotations
        for ins in instances:
            if ins.label != args.category_name:
                # 如标签里出现其他类，默认过滤
                continue

            x, y, w, h = clamp_bbox(ins.x, ins.y, ins.w, ins.h, image_w, image_h)

            keypoints_flat: List[float] = []
            num_visible = 0
            for kname in CAT_27_KEYPOINTS:
                if kname in ins.keypoints_xyv:
                    kx, ky, kv = ins.keypoints_xyv[kname]
                    keypoints_flat.extend([float(kx), float(ky), int(kv)])
                    if kv > 0:
                        num_visible += 1
                else:
                    keypoints_flat.extend([0.0, 0.0, 0])

            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "bbox": [x, y, w, h],
                    "area": float(w * h),
                    "iscrowd": 0,
                    "keypoints": keypoints_flat,
                    "num_keypoints": num_visible,
                }
            )
            ann_id += 1

        image_id += 1

    return coco


def main() -> None:
    args = parse_args()

    in_path = Path(args.input_json)
    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tasks = load_ls_tasks(in_path)
    coco = build_coco(tasks, args)

    out_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Done. COCO json saved to: {out_path}")
    print(f"images: {len(coco['images'])}")
    print(f"annotations: {len(coco['annotations'])}")


if __name__ == "__main__":
    main()
