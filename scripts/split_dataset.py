from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path
from typing import List


def split_files(files: List[Path], train_ratio: float, val_ratio: float, seed: int) -> tuple[list[Path], list[Path], list[Path]]:
    random.Random(seed).shuffle(files)
    n = len(files)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = files[:n_train]
    val = files[n_train : n_train + n_val]
    test = files[n_train + n_val :]
    return train, val, test


def copy_split(split: List[Path], target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for p in split:
        shutil.copy2(p, target_dir / p.name)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split extracted frames into train/val/test")
    parser.add_argument("--input_dir", default="data/raw_frames", help="Extracted frames directory")
    parser.add_argument("--output_dir", default="data/splits", help="Split output directory")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio < 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("Invalid ratios: require train_ratio>0, val_ratio>=0, train+val<1")

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    imgs = sorted([p for p in input_dir.glob("*.jpg")])
    if not imgs:
        raise FileNotFoundError(f"No jpg frames found in {input_dir}")

    train, val, test = split_files(imgs, args.train_ratio, args.val_ratio, args.seed)

    copy_split(train, output_dir / "train" / "images")
    copy_split(val, output_dir / "val" / "images")
    copy_split(test, output_dir / "test" / "images")

    print(f"Done. train={len(train)} val={len(val)} test={len(test)}")


if __name__ == "__main__":
    main()
