from backend.app.core.config import settings

def test_settings_initialization():
    assert settings.PROJECT_NAME == "Edge AIoT Fall Detection System"
    assert settings.API_V1_STR == "/api/v1"
    assert settings.WS_VIDEO_PATH == "/ws/video"
    assert settings.WS_TELEMETRY_PATH == "/ws/telemetry"
    assert settings.SLIDING_WINDOW_SIZE == 30
    assert settings.NUM_KEYPOINTS == 17
