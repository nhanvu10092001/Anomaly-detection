import importlib.util
from pathlib import Path

import pytest
import yaml

from ml_pipeline.tests.conftest import make_kaggle_like_layout, write_echo_cache

_SPEC = importlib.util.spec_from_file_location(
    "prep01", Path(__file__).resolve().parents[1] / "01_prepare_dataset_model1.py"
)
_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_mod)
prepare_coco_pose = _mod.prepare_coco_pose


def test_two_pass_prepare(tiny_coco_with_images, tmp_path):
    ann_dir, img_root = make_kaggle_like_layout(tiny_coco_with_images, tmp_path)
    out = tmp_path / "out"
    y1 = prepare_coco_pose(ann_dir, img_root, out, n_train=2, seed=0, link_mode="copy")
    d1 = yaml.safe_load(Path(y1).read_text())
    assert d1["kpt_shape"] == [17, 3] and "kd_kpt_shape" not in d1
    assert d1["flip_idx"] == [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
    assert d1["train"] == "train_subset.txt" and d1["val"] == "val2017.txt"
    assert not (out / "labels/train2017").exists()  # pass 1 writes no train labels
    # val: images with >=1 kept person (A and C), 17 keypoints
    vlines = (out / "labels/val2017/000000000001.txt").read_text().splitlines()
    assert len(vlines[0].split()) == 5 + 17 * 3
    assert not (out / "labels/val2017/000000000002.txt").exists()
    # image lists point under out_root/images with absolute paths
    for name, split in (("train_subset.txt", "train2017"), ("val2017.txt", "val2017")):
        paths = [Path(p) for p in (out / name).read_text().split()]
        assert paths and all(p.is_absolute() and (out / "images" / split) in p.parents for p in paths)
        assert all(p.exists() for p in paths)
    assert len((out / "val2017.txt").read_text().split()) == 2

    ids1 = (out / "train_subset_ids.txt").read_text()
    assert len(ids1.split()) == 2
    cache = write_echo_cache(tmp_path / "t.npz", ids1)
    (out / "labels/train2017").mkdir(parents=True, exist_ok=True)
    (out / "labels/train2017/train2017.cache").write_text("stale")
    (out / "labels/train2017.cache").write_text("stale")
    y2 = prepare_coco_pose(
        ann_dir, img_root, out, n_train=2, seed=0, teacher_cache=cache, link_mode="copy"
    )
    assert yaml.safe_load(Path(y2).read_text())["kd_kpt_shape"] == [34, 3]
    assert (out / "train_subset_ids.txt").read_text() == ids1
    assert not (out / "labels/train2017/train2017.cache").exists()
    assert not (out / "labels/train2017.cache").exists()
    line = next((out / "labels/train2017").glob("*.txt")).read_text().splitlines()[0]
    assert len(line.split()) == 5 + 34 * 3


def test_rerun_is_idempotent_and_subset_mismatch_errors(tiny_coco_with_images, tmp_path):
    ann_dir, img_root = make_kaggle_like_layout(tiny_coco_with_images, tmp_path)
    out = tmp_path / "out"
    prepare_coco_pose(ann_dir, img_root, out, n_train=2, seed=0, link_mode="copy")
    ids1 = (out / "train_subset_ids.txt").read_text()
    prepare_coco_pose(ann_dir, img_root, out, n_train=2, seed=0, link_mode="copy")
    assert (out / "train_subset_ids.txt").read_text() == ids1
    with pytest.raises(ValueError, match="n_train|seed"):
        prepare_coco_pose(ann_dir, img_root, out, n_train=1, seed=0, link_mode="copy")
    with pytest.raises(ValueError, match="n_train|seed"):
        prepare_coco_pose(ann_dir, img_root, out, n_train=2, seed=5, link_mode="copy")
    assert (out / "train_subset_ids.txt").read_text() == ids1
