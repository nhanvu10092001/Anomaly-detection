import os
import sys
from pathlib import Path
from pydantic import BaseModel

_EDGE_DIR = str(Path(__file__).resolve().parent)
if _EDGE_DIR not in sys.path:
    sys.path.insert(0, _EDGE_DIR)

from yaml_config import load_yaml_settings

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


class EdgeSettings(BaseModel):
    DEVICE_ID: str
    BACKEND_WS_URL: str

    KAFKA_BOOTSTRAP_SERVERS: str
    KAFKA_TOPIC_TELEMETRY: str
    KAFKA_TOPIC_ALERTS: str
    KAFKA_TOPIC_COMMANDS: str

    FRAME_INTERVAL_SEC: float
    STREAM_FPS: int = 60
    TELEMETRY_KAFKA_INTERVAL_SEC: float = 5.0
    ALERT_COOLDOWN_SEC: float
    RECONNECT_DELAY_SEC: float

    ENABLE_AUDIO_ALARM: bool
    ALARM_COOLDOWN_SEC: float
    ALARM_DURATION_SEC: float
    BUZZER_GPIO_PIN: int | None = None

    # ---- Inference ----
    SLIDING_WINDOW_SIZE: int
    NUM_KEYPOINTS: int
    VIDEO_SOURCE: int | str = 0
    DEBOUNCE_WINDOW: int
    DEBOUNCE_MIN: int

    PERSON_GATE_MODEL_PATH: str = "assets/checkpoints/person_gate_int8.onnx"
    PERSON_GATE_THRESH: float = 0.35
    PERSON_GATE_GRACE_SEC: float = 1.0

    POSE_MODEL_PATH: str
    POSE_CONF_THRESH: float
    POSE_IMGSZ: int
    POSE_DEVICE: str

    TRACKER_MAX_AGE: int = 15
    TRACKER_MIN_HITS: int = 1
    TRACK_TTL_SEC: float = 3.0

    DEFAULT_ANOMALY_MODEL: str
    ANOMALY_MODELS: dict[str, dict]

    @property
    def STREAM_INTERVAL_SEC(self) -> float:
        return 1.0 / max(1, int(self.STREAM_FPS))

    @property
    def ANOMALY_THRESHOLD(self) -> float:
        return float(self.ANOMALY_MODELS[self.DEFAULT_ANOMALY_MODEL]["threshold"])

    @property
    def BACKEND_HTTP_URL(self) -> str:
        from urllib.parse import urlparse
        parsed = urlparse(self.BACKEND_WS_URL)
        scheme = "https" if parsed.scheme == "wss" else "http"
        return f"{scheme}://{parsed.netloc}"


settings = load_yaml_settings(EdgeSettings, DEFAULT_CONFIG_PATH, "EDGE_CONFIG")
settings.BACKEND_WS_URL = settings.BACKEND_WS_URL.format(device_id=settings.DEVICE_ID)
