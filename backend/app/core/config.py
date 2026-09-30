from pydantic import BaseModel

class Settings(BaseModel):
    PROJECT_NAME: str = "Edge AIoT Fall Detection System"
    API_V1_STR: str = "/api/v1"
    WS_VIDEO_PATH: str = "/ws/video"
    WS_TELEMETRY_PATH: str = "/ws/telemetry"
    SLIDING_WINDOW_SIZE: int = 30
    NUM_KEYPOINTS: int = 17
    ANOMALY_THRESHOLD: float = 0.035
    CORS_ORIGINS: list[str] = ["http://localhost:3000", "http://127.0.0.1:3000"]

settings = Settings()
