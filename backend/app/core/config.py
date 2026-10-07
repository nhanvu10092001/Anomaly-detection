import os
from pydantic import BaseModel

from backend.app.core.yaml_config import load_yaml_settings

DEFAULT_CONFIG_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../config.yaml"))


class Settings(BaseModel):
    PROJECT_NAME: str
    API_V1_STR: str
    WS_VIDEO_PATH: str
    WS_TELEMETRY_PATH: str
    CORS_ORIGINS: list[str]

    DATABASE_URL: str

    KAFKA_BOOTSTRAP_SERVERS: str
    KAFKA_TOPIC_ALERTS: str
    KAFKA_TOPIC_TELEMETRY: str
    KAFKA_TOPIC_COMMANDS: str
    KAFKA_GROUP_ID: str

    MINIO_ENDPOINT: str
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET: str
    MINIO_PUBLIC_URL: str

    SLIDING_WINDOW_SIZE: int
    NUM_KEYPOINTS: int
    FRAME_INTERVAL_SEC: float
    VIDEO_SOURCE: str | None = None
    DEBOUNCE_WINDOW: int
    DEBOUNCE_MIN: int

    POSE_MODEL_PATH: str
    POSE_CONF_THRESH: float
    POSE_IMGSZ: int
    POSE_DEVICE: str

    DEFAULT_ANOMALY_MODEL: str
    ANOMALY_MODELS: dict[str, dict]

    ADL_CLIPS: list[str]
    FALL_CLIPS: list[str]

    @property
    def ANOMALY_THRESHOLD(self) -> float:
        return float(self.ANOMALY_MODELS[self.DEFAULT_ANOMALY_MODEL]["threshold"])


settings = load_yaml_settings(Settings, DEFAULT_CONFIG_PATH, "BACKEND_CONFIG")
