"""Cache ViTPose-Huge keypoint predictions on COCO GT boxes (run on a GPU, e.g. Kaggle)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_pipeline.models.compression.coco_pose_labels import load_person_instances  # noqa: E402
from ml_pipeline.models.compression.vitpose_teacher import (  # noqa: E402
    DEFAULT_MODEL_ID,
    VitPoseTeacher,
    build_teacher_cache,
    evaluate_teacher_on_val,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True, type=Path, help="person_keypoints_train2017.json")
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--subset-file", required=True, type=Path, help="one image id per line")
    ap.add_argument("--out", required=True, type=Path, help="teacher_cache.npz")
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--eval-val-ann", type=Path)
    ap.add_argument("--eval-val-images", type=Path)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    teacher = VitPoseTeacher(args.model_id, device=args.device, batch_size=args.batch_size)
    if args.eval_val_ann:
        if not args.eval_val_images:
            ap.error("--eval-val-images is required with --eval-val-ann")
        val_ap = evaluate_teacher_on_val(
            args.eval_val_ann, args.eval_val_images, teacher,
            args.out.with_name("teacher_val_predictions.json"),
        )
        print(f"teacher val AP (GT boxes): {val_ap:.4f}")
        if val_ap < 0.75:
            sys.exit(f"teacher val AP {val_ap:.4f} < 0.75: fix preprocessing (bbox xywh, scale) before caching")
    records = load_person_instances(args.ann)
    ids = [int(x) for x in args.subset_file.read_text().split()]
    missing = [i for i in ids if i not in records]
    if missing:
        print(f"warning: {len(missing)} subset ids have no usable instances; skipped")
    n = build_teacher_cache(records, [i for i in ids if i in records], args.images, teacher, args.out)
    print(f"wrote {n} instances to {args.out}")


if __name__ == "__main__":
    main()
