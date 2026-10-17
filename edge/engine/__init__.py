import sys
from pathlib import Path

_EDGE_DIR = str(Path(__file__).resolve().parent.parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from config import settings
from yaml_config import resolve_asset_path
from .preprocessor import PosePreprocessor
from .pose_detector import PoseDetector
from .person_gate import PersonPresenceGate
from .tracker import PersonTracker
from .model_manager import ModelManager
from .pipeline import InferencePipeline


def build_edge_pipeline(video_source: int | str | None = None) -> InferencePipeline:
    """Khởi tạo 3-Stage AI Inference Pipeline hoàn toàn độc lập tại Edge."""
    chosen_source = settings.VIDEO_SOURCE if video_source is None else video_source
    person_gate = PersonPresenceGate(
        model_path=settings.PERSON_GATE_MODEL_PATH,
        threshold=settings.PERSON_GATE_THRESH,
        grace_period_sec=settings.PERSON_GATE_GRACE_SEC,
        resolve_asset_path_fn=resolve_asset_path,
    )
    tracker = PersonTracker(
        max_age=settings.TRACKER_MAX_AGE,
        min_hits=settings.TRACKER_MIN_HITS,
    )
    model_manager = ModelManager(
        anomaly_models=settings.ANOMALY_MODELS,
        default_model=settings.DEFAULT_ANOMALY_MODEL,
        default_threshold=settings.ANOMALY_THRESHOLD,
        resolve_asset_path_fn=resolve_asset_path,
        device=settings.POSE_DEVICE,
    )
    pose_detector = PoseDetector(
        model_path=settings.POSE_MODEL_PATH,
        conf_thresh=settings.POSE_CONF_THRESH,
        device=settings.POSE_DEVICE,
        imgsz=settings.POSE_IMGSZ,
        resolve_asset_path_fn=resolve_asset_path,
    )
    preprocessor = PosePreprocessor(window_size=settings.SLIDING_WINDOW_SIZE)
    return InferencePipeline(
        preprocessor=preprocessor,
        pose_detector=pose_detector,
        model_manager=model_manager,
        window_size=settings.SLIDING_WINDOW_SIZE,
        debounce_window=settings.DEBOUNCE_WINDOW,
        debounce_min=settings.DEBOUNCE_MIN,
        video_source=chosen_source,
        person_gate=person_gate,
        tracker=tracker,
        track_ttl_sec=settings.TRACK_TTL_SEC,
    )


__all__ = [
    "PosePreprocessor",
    "PoseDetector",
    "PersonPresenceGate",
    "PersonTracker",
    "ModelManager",
    "InferencePipeline",
    "build_edge_pipeline",
]
