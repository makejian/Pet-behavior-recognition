from __future__ import annotations

import argparse
import json
from pathlib import Path


def write_labelme_template(path: Path, keypoints: list[str]) -> None:
    template = {
        "version": "5.5.0",
        "flags": {},
        "shapes": [
            {
                "label": "cat_bbox",
                "points": [[100, 100], [500, 400]],
                "group_id": 1,
                "shape_type": "rectangle",
                "flags": {},
            }
        ]
        + [
            {
                "label": kp,
                "points": [[120 + i * 8, 120 + i * 4]],
                "group_id": 1,
                "shape_type": "point",
                "flags": {"visibility": 2},
            }
            for i, kp in enumerate(keypoints)
        ],
        "imagePath": "example.jpg",
        "imageData": None,
        "imageHeight": 720,
        "imageWidth": 1280,
    }
    path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")


def write_coco_skeleton_template(path: Path, keypoints: list[str], edges: list[list[int]]) -> None:
    data = {
        "info": {"description": "Cat keypoint template"},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "cat",
                "supercategory": "animal",
                "keypoints": keypoints,
                "skeleton": edges,
            }
        ],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Create annotation scaffolds for detector and pose training")
    parser.add_argument("--output_dir", default="data/annotations", help="Output annotation directory")
    parser.add_argument("--skeleton_cfg", default="src/config/default.yaml", help="YAML config with keypoint names")
    args = parser.parse_args()

    import yaml

    with open(args.skeleton_cfg, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    keypoints = cfg["skeleton"]["keypoints"]
    edges = cfg["skeleton"]["edges"]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    write_labelme_template(out / "labelme_template.json", keypoints)
    write_coco_skeleton_template(out / "coco_pose_template.json", keypoints, edges)

    readme = out / "README_ANNOTATION.txt"
    readme.write_text(
        """
1) 推荐标注器：Labelme / CVAT / COCO Annotator
2) 检测数据：导出 COCO bbox（category=cat）
3) 关键点数据：导出 COCO keypoints，类别名必须为 cat，keypoints 顺序必须与 src/config/default.yaml 一致
4) 将导出的文件命名为：
   - instances_cat_train.json / instances_cat_val.json
   - cat_keypoints_train.json / cat_keypoints_val.json
   并放到 data/annotations/
""".strip(),
        encoding="utf-8",
    )

    print(f"Annotation scaffolds generated at: {out}")


if __name__ == "__main__":
    main()
