import os
from pydantic import BaseModel

from backend.app.core.yaml_config import load_yaml_settings

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.yaml")


class EdgeSettings(BaseModel):
    DEVICE_ID: str
    BACKEND_WS_URL: str

    KAFKA_BOOTSTRAP_SERVERS: str
    KAFKA_TOPIC_TELEMETRY: str
    KAFKA_TOPIC_ALERTS: str
    KAFKA_TOPIC_COMMANDS: str

    MINIO_ENDPOINT: str
    MINIO_ACCESS_KEY: str
    MINIO_SECRET_KEY: str
    MINIO_BUCKET: str
    MINIO_PUBLIC_URL: str

    FRAME_INTERVAL_SEC: float
    ALERT_COOLDOWN_SEC: float
    RECONNECT_DELAY_SEC: float
    SIMULATE_FALL_TRIGGER_FILE: str
    SIMULATE_FALL_DURATION_SEC: float

    ENABLE_AUDIO_ALARM: bool
    ALARM_COOLDOWN_SEC: float
    ALARM_DURATION_SEC: float
    BUZZER_GPIO_PIN: int | None = None


settings = load_yaml_settings(EdgeSettings, DEFAULT_CONFIG_PATH, "EDGE_CONFIG")
settings.BACKEND_WS_URL = settings.BACKEND_WS_URL.format(device_id=settings.DEVICE_ID)
