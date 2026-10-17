import os
from pydantic import BaseModel

from app.core.yaml_config import load_yaml_settings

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

    FRAME_INTERVAL_SEC: float = 0.1
    DEFAULT_THRESHOLD: float = 0.45


settings = load_yaml_settings(Settings, DEFAULT_CONFIG_PATH, "BACKEND_CONFIG")
