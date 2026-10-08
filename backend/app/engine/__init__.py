from backend.app.core.config import settings
from backend.app.core.yaml_config import resolve_asset_path
from .preprocessor import PosePreprocessor
from .pose_detector import PoseDetector
from .model_manager import ModelManager
from .pipeline import RealVideoClipPlayer, InferencePipeline

model_manager = ModelManager(
    anomaly_models=settings.ANOMALY_MODELS,
    default_model=settings.DEFAULT_ANOMALY_MODEL,
    default_threshold=settings.ANOMALY_THRESHOLD,
    resolve_asset_path_fn=resolve_asset_path,
    device=settings.POSE_DEVICE
)

pose_detector = PoseDetector(
    model_path=settings.POSE_MODEL_PATH,
    conf_thresh=settings.POSE_CONF_THRESH,
    device=settings.POSE_DEVICE,
    imgsz=settings.POSE_IMGSZ,
    resolve_asset_path_fn=resolve_asset_path
)

preprocessor = PosePreprocessor(window_size=settings.SLIDING_WINDOW_SIZE)

clip_player = RealVideoClipPlayer(
    adl_clips=settings.ADL_CLIPS,
    fall_clips=settings.FALL_CLIPS
)

pipeline = InferencePipeline(
    preprocessor=preprocessor,
    pose_detector=pose_detector,
    model_manager=model_manager,
    clip_player=clip_player,
    window_size=settings.SLIDING_WINDOW_SIZE,
    debounce_window=settings.DEBOUNCE_WINDOW,
    debounce_min=settings.DEBOUNCE_MIN,
    video_source=settings.VIDEO_SOURCE
)
