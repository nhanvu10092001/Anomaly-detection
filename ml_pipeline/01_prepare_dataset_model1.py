"""
Pipeline Step 1: prepare COCO-Pose data for Model 1 (YOLOv8n-pose + ViTPose KD), Kaggle-ready.

Run twice:
  pass 1 (no --teacher-cache): pick a seeded train subset, link/copy its images, write 17-kpt val
          labels, write train_subset_ids.txt (one image id per line; input of 01b_cache_vitpose_teacher.py).
  pass 2 (--teacher-cache):    merge the teacher cache into 34-kpt train labels and add kd_kpt_shape
          to the data YAML.

Ultralytics resolves labels by replacing /images/ with /labels/ in each image path, so the image
lists point at out_root/images/... (links or copies), never at the read-only input dataset.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Literal

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_pipeline.models.compression.coco_pose_labels import (  # noqa: E402
    load_person_instances,
    select_subset,
    write_labels,
)
from ml_pipeline.models.compression.vitpose_teacher import load_teacher_cache  # noqa: E402

COCO_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]


def _place(src: Path, dst: Path, link_mode: str) -> None:
    """Link or copy one image; keep an existing good file, replace a broken link."""
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if link_mode == "symlink":
        dst.symlink_to(src.resolve())
    elif link_mode == "copy":
        shutil.copyfile(src, dst)
    else:
        raise ValueError(f"unknown link_mode {link_mode!r}")


def _place_images(records, ids, src_dir: Path, dst_dir: Path, link_mode: str) -> list[Path]:
    out = []
    for iid in ids:
        name = records[iid].file_name
        src = src_dir / name
        if not src.exists():
            raise FileNotFoundError(f"image listed in annotations not found: {src}")
        dst = dst_dir / name
        _place(src, dst, link_mode)
        out.append(dst)
    return out


def _train_subset_ids(records, out_root: Path, n_train: int, seed: int) -> list[int]:
    ids_path = out_root / "train_subset_ids.txt"
    meta_path = out_root / "train_subset_meta.json"
    if ids_path.exists():
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if meta != {"n_train": n_train, "seed": seed}:
            raise ValueError(
                f"{ids_path} was written with {meta}, but this run has "
                f"n_train={n_train}, seed={seed}; use a new --out-root or the same n_train/seed"
            )
        return [int(t) for t in ids_path.read_text().split()]
    ids = select_subset(records, n_train, seed)
    ids_path.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8")
    meta_path.write_text(json.dumps({"n_train": n_train, "seed": seed}), encoding="utf-8")
    return ids


def _write_list(path: Path, files: list[Path]) -> None:
    path.write_text("".join(f"{p.as_posix()}\n" for p in files), encoding="utf-8")


def prepare_coco_pose(
    ann_dir: Path,
    images_root: Path,
    out_root: Path,
    n_train: int = 20000,
    seed: int = 0,
    teacher_cache: Path | None = None,
    link_mode: Literal["symlink", "copy"] = "symlink",
) -> Path:
    ann_dir, images_root = Path(ann_dir), Path(images_root)
    out_root = Path(out_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    train_recs = load_person_instances(ann_dir / "person_keypoints_train2017.json")
    val_recs = load_person_instances(ann_dir / "person_keypoints_val2017.json")

    train_ids = _train_subset_ids(train_recs, out_root, n_train, seed)
    train_files = _place_images(
        train_recs, train_ids, images_root / "train2017", out_root / "images" / "train2017", link_mode
    )
    _write_list(out_root / "train_subset.txt", train_files)

    val_ids = sorted(val_recs)
    val_files = _place_images(
        val_recs, val_ids, images_root / "val2017", out_root / "images" / "val2017", link_mode
    )
    _write_list(out_root / "val2017.txt", val_files)
    n_val_inst = write_labels(val_recs, val_ids, out_root / "labels" / "val2017")

    cfg = {
        "path": str(out_root),
        "train": "train_subset.txt",
        "val": "val2017.txt",
        "kpt_shape": [17, 3],
        "flip_idx": COCO_FLIP_IDX,
        "names": {0: "person"},
    }
    if teacher_cache is not None:
        teacher = load_teacher_cache(Path(teacher_cache))
        n_train_inst = write_labels(train_recs, train_ids, out_root / "labels" / "train2017", teacher)
        cfg["kd_kpt_shape"] = [34, 3]
        print(f"train: {len(train_ids)} images, {n_train_inst} instances (34 kpts)")
    else:
        print(f"train subset: {len(train_ids)} images (labels written in pass 2 with --teacher-cache)")
    print(f"val: {len(val_ids)} images, {n_val_inst} instances (17 kpts)")

    yaml_path = out_root / "coco-pose-kd.yaml"
    yaml_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"data yaml: {yaml_path}")
    return yaml_path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ann-dir", required=True, type=Path,
                    help="dir with person_keypoints_{train,val}2017.json")
    ap.add_argument("--images-root", required=True, type=Path, help="dir containing train2017/ and val2017/")
    ap.add_argument("--out-root", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--teacher-cache", type=Path, default=None)
    ap.add_argument("--link-mode", choices=["symlink", "copy"], default="symlink")
    a = ap.parse_args()
    prepare_coco_pose(a.ann_dir, a.images_root, a.out_root, a.n_train, a.seed, a.teacher_cache, a.link_mode)


if __name__ == "__main__":
    main()
