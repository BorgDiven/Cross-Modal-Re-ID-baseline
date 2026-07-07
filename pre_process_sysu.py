import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


RGB_CAMERAS = ["cam1", "cam2", "cam4", "cam5"]
IR_CAMERAS = ["cam3", "cam6"]


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess SYSU-MM01 for AGW training.")
    parser.add_argument("--data_path", default="/root/data/sysu/phase2b_v1p1_unpack/sysu_filtered/")
    parser.add_argument("--max_id", default=533, type=int)
    return parser.parse_args()


def read_split(path: Path, max_id: int) -> list[str]:
    raw = path.read_text(encoding="utf-8").strip()
    ids = [int(item) for item in raw.split(",") if item.strip()]
    return [f"{pid:04d}" for pid in ids if pid <= max_id]


def collect_images(data_path: Path, ids: list[str], cameras: list[str]) -> list[Path]:
    files: list[Path] = []
    for pid in sorted(ids):
        for cam in cameras:
            img_dir = data_path / cam / pid
            if img_dir.is_dir():
                files.extend(sorted(img_dir.glob("*.jpg")))
    return files


def pid_from_path(img_path: Path) -> int:
    return int(img_path.parent.name)


def read_imgs(train_image: list[Path], pid2label: dict[int, int]):
    train_img = []
    train_label = []
    for img_path in train_image:
        img = Image.open(img_path).convert("RGB")
        img = img.resize((144, 288), Image.LANCZOS)
        train_img.append(np.array(img))
        train_label.append(pid2label[pid_from_path(img_path)])
    return np.array(train_img), np.array(train_label)


def main():
    args = parse_args()
    data_path = Path(args.data_path).resolve()
    if not data_path.is_dir():
        raise SystemExit(f"data_path not found: {data_path}")

    train_ids = read_split(data_path / "exp" / "train_id.txt", args.max_id)
    val_ids = read_split(data_path / "exp" / "val_id.txt", args.max_id)
    trainval_ids = train_ids + val_ids

    files_rgb = collect_images(data_path, trainval_ids, RGB_CAMERAS)
    files_ir = collect_images(data_path, trainval_ids, IR_CAMERAS)
    if not files_rgb or not files_ir:
        raise SystemExit(f"Empty training files: rgb={len(files_rgb)} ir={len(files_ir)}")

    pid_container = sorted({pid_from_path(img_path) for img_path in files_ir})
    pid2label = {pid: label for label, pid in enumerate(pid_container)}

    train_img, train_label = read_imgs(files_rgb, pid2label)
    np.save(data_path / "train_rgb_resized_img.npy", train_img)
    np.save(data_path / "train_rgb_resized_label.npy", train_label)

    train_img, train_label = read_imgs(files_ir, pid2label)
    np.save(data_path / "train_ir_resized_img.npy", train_img)
    np.save(data_path / "train_ir_resized_label.npy", train_label)

    print(f"data_path={data_path}")
    print(f"train_ids={len(train_ids)} val_ids={len(val_ids)} trainval_ids={len(trainval_ids)}")
    print(f"rgb_images={len(files_rgb)} ir_images={len(files_ir)} classes={len(pid2label)}")


if __name__ == "__main__":
    main()
