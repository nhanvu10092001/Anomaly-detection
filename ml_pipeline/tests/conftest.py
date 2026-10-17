import json

import cv2
import numpy as np
import pytest

A_ID, B_ID, C_ID = 1, 2, 3
W, H = 64, 48


def _kpts(x0, y0):
    """17 keypoints inside the 64x48 image, all labelled visible (v=2)."""
    out = []
    for i in range(17):
        out += [x0 + (i % 4) * 3 + 0.5, y0 + (i // 4) * 4 + 0.5, 2]
    return out


def _ann(ann_id, image_id, bbox, kpts, num_kpts, iscrowd=0):
    return {
        "id": ann_id,
        "image_id": image_id,
        "category_id": 1,
        "iscrowd": iscrowd,
        "bbox": bbox,
        "area": bbox[2] * bbox[3],
        "keypoints": kpts,
        "num_keypoints": num_kpts,
    }


@pytest.fixture
def tiny_coco(tmp_path):
    data = {
        "images": [
            {"id": i, "file_name": f"{i:012d}.jpg", "width": W, "height": H}
            for i in (A_ID, B_ID, C_ID)
        ],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [
            _ann(12, A_ID, [30, 5, 25, 30], _kpts(30, 6), 17),
            _ann(11, A_ID, [2, 4, 20, 36], _kpts(3, 5), 17),
            _ann(13, A_ID, [50, 40, 10, 6], [0] * 51, 0),
            _ann(14, B_ID, [5, 5, 40, 40], _kpts(6, 6), 17, iscrowd=1),
            _ann(21, C_ID, [10, 8, 30, 30], _kpts(11, 9), 17),
        ],
    }
    p = tmp_path / "person_keypoints_tiny.json"
    p.write_text(json.dumps(data))
    return p


@pytest.fixture
def tiny_coco_with_images(tiny_coco, tmp_path):
    """(ann_json, images_dir) with black 64x48 images written for every listed image."""
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    for im in json.loads(tiny_coco.read_text())["images"]:
        cv2.imwrite(str(img_dir / im["file_name"]), np.zeros((H, W, 3), np.uint8))
    return tiny_coco, img_dir
