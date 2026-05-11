from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Set


def load_required_names(coco_json: Path) -> Set[str]:
    data = json.loads(coco_json.read_text(encoding="utf-8"))
    images = data.get("images", [])
    names = {Path(img["file_name"]).name for img in images if "file_name" in img}
    return names


def build_name_index(source_root: Path, exts: Set[str]) -> Dict[str, List[Path]]:
    index: Dict[str, List[Path]] = {}
    for p in source_root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in exts:
            continue
        index.setdefault(p.name, []).append(p)
    return index


def copy_images(
    required_names: Set[str],
    index: Dict[str, List[Path]],
    output_dir: Path,
    overwrite: bool,
) -> tuple[int, int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    missing = 0
    ambiguous = 0

    for name in sorted(required_names):
        candidates = index.get(name, [])

        if not candidates:
            missing += 1
            continue

        if len(candidates) > 1:
            ambiguous += 1

        src = candidates[0]
        dst = output_dir / name

        if dst.exists() and not overwrite:
            continue

        shutil.copy2(src, dst)
        copied += 1

    return copied, missing, ambiguous


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Copy required images from a large source gallery based on COCO json file_name entries."
    )
    parser.add_argument("--source_root", default=r"D:\maomi\guge\data\splits\zong", help="Large source image root")
    parser.add_argument("--train_json", default="data/annotations/cat_keypoints_train.json")
    parser.add_argument("--val_json", default="data/annotations/cat_keypoints_val.json")
    parser.add_argument("--train_out", default="data/splits/train/images")
    parser.add_argument("--val_out", default="data/splits/val/images")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing files")
    parser.add_argument(
        "--exts",
        default=".jpg,.jpeg,.png,.webp",
        help="Allowed image extensions, comma separated",
    )
    args = parser.parse_args()

    source_root = Path(args.source_root)
    train_json = Path(args.train_json)
    val_json = Path(args.val_json)
    train_out = Path(args.train_out)
    val_out = Path(args.val_out)

    if not source_root.exists():
        raise FileNotFoundError(f"source_root not found: {source_root}")
    if not train_json.exists():
        raise FileNotFoundError(f"train_json not found: {train_json}")
    if not val_json.exists():
        raise FileNotFoundError(f"val_json not found: {val_json}")

    exts = {e.strip().lower() for e in args.exts.split(",") if e.strip()}

    print(f"[1/3] indexing source images from: {source_root}")
    index = build_name_index(source_root, exts)
    print(f"indexed unique names: {len(index)}")

    print("[2/3] syncing train images")
    train_required = load_required_names(train_json)
    t_copied, t_missing, t_ambiguous = copy_images(
        train_required, index, train_out, args.overwrite
    )

    print("[3/3] syncing val images")
    val_required = load_required_names(val_json)
    v_copied, v_missing, v_ambiguous = copy_images(
        val_required, index, val_out, args.overwrite
    )

    print("\n=== Summary ===")
    print(
        f"train: required={len(train_required)}, copied={t_copied}, missing={t_missing}, ambiguous_name={t_ambiguous}"
    )
    print(
        f"val  : required={len(val_required)}, copied={v_copied}, missing={v_missing}, ambiguous_name={v_ambiguous}"
    )
    print("Note: ambiguous_name means same filename exists in multiple folders; the first match was used.")


if __name__ == "__main__":
    main()
