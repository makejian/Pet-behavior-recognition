from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import yaml


def yaml_load(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(path: str | Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def compute_iou(box1: List[float], box2: List[float]) -> float:
    x11, y11, x12, y12 = box1
    x21, y21, x22, y22 = box2

    inter_x1 = max(x11, x21)
    inter_y1 = max(y11, y21)
    inter_x2 = min(x12, x22)
    inter_y2 = min(y12, y22)

    if inter_x2 <= inter_x1 or inter_y2 <= inter_y1:
        return 0.0

    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    area1 = max(0.0, (x12 - x11) * (y12 - y11))
    area2 = max(0.0, (x22 - x21) * (y22 - y21))
    union = area1 + area2 - inter_area
    return float(inter_area / union) if union > 0 else 0.0


def clip_bbox(bbox: List[float], w: int, h: int) -> List[float]:
    x1, y1, x2, y2 = bbox
    x1 = max(0.0, min(float(w - 1), x1))
    y1 = max(0.0, min(float(h - 1), y1))
    x2 = max(x1 + 1.0, min(float(w), x2))
    y2 = max(y1 + 1.0, min(float(h), y2))
    return [x1, y1, x2, y2]
