import numpy as np
import pytest

from ml_pipeline.models.compression.coco_pose_labels import (
    format_label_line,
    load_person_instances,
    select_subset,
    write_labels,
)
from ml_pipeline.tests.conftest import A_ID, C_ID


def test_load_filters_crowd_and_no_keypoint(tiny_coco):
    recs = load_person_instances(tiny_coco)
    assert sorted(recs) == [A_ID, C_ID]
    assert [i.ann_id for i in recs[A_ID].instances] == [11, 12]


def test_select_subset_deterministic(tiny_coco):
    recs = load_person_instances(tiny_coco)
    assert select_subset(recs, 1, seed=0) == select_subset(recs, 1, seed=0)
    assert select_subset(recs, 99, seed=0) == sorted(recs)


def test_label_line_17_and_34(tiny_coco):
    rec = load_person_instances(tiny_coco)[A_ID]
    inst = rec.instances[0]
    assert len(format_label_line(inst, rec.width, rec.height).split()) == 5 + 17 * 3
    t = np.concatenate([inst.keypoints[:, :2], np.full((17, 1), 0.9)], 1)
    assert len(format_label_line(inst, rec.width, rec.height, t).split()) == 5 + 34 * 3


def test_teacher_out_of_image_clipped_and_zeroed(tiny_coco):
    rec = load_person_instances(tiny_coco)[A_ID]
    inst = rec.instances[0]
    t = np.tile([[-5.0, rec.height + 5.0, 0.9]], (17, 1))
    vals = np.array(
        format_label_line(inst, rec.width, rec.height, t).split()[5 + 51 :], float
    ).reshape(17, 3)
    assert (vals[:, :2] >= 0).all() and (vals[:, :2] <= 1).all() and (vals[:, 2] == 0).all()


def test_write_labels_removes_cache_and_requires_teacher(tiny_coco, tmp_path):
    recs = load_person_instances(tiny_coco)
    d = tmp_path / "labels" / "train2017"
    d.mkdir(parents=True)
    (d / "x.cache").write_text("stale")
    sibling = d.with_suffix(".cache")  # Ultralytics 8.4.180 writes labels/train2017.cache
    sibling.write_text("stale")
    assert write_labels(recs, sorted(recs), d) == 3
    assert not (d / "x.cache").exists() and not sibling.exists()
    with pytest.raises(KeyError):
        write_labels(recs, sorted(recs), d, teacher={11: np.zeros((17, 3))})


def test_nonfinite_or_out_of_range_teacher_values_are_sanitised(tiny_coco):
    """NaN/inf coords or scores, and scores < 0 or > 1, would make Ultralytics drop the image: never emit them."""
    rec = load_person_instances(tiny_coco)[A_ID]
    inst = rec.instances[0]
    t = np.tile([[20.0, 20.0, 0.9]], (17, 1))
    t[0, 0] = np.nan  # NaN x -> coord finite in [0, 1], score 0
    t[1, 1] = np.inf  # inf y -> coord finite in [0, 1], score 0
    t[2, 2] = np.nan  # NaN score -> 0
    t[3, 2] = -0.5  # negative score -> 0
    t[4, 2] = 1.7  # > 1 -> 1
    vals = np.array(format_label_line(inst, rec.width, rec.height, t).split()[5 + 51 :], float).reshape(17, 3)
    assert np.isfinite(vals).all()
    assert (vals >= 0).all() and (vals <= 1).all()
    assert vals[0, 2] == 0 and vals[1, 2] == 0 and vals[2, 2] == 0 and vals[3, 2] == 0
    assert vals[4, 2] == 1.0 and vals[5, 2] == pytest.approx(0.9)
