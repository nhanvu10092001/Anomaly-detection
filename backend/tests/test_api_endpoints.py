from fastapi.testclient import TestClient
from backend.app.main import app

client = TestClient(app)

def test_get_models_list():
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "active_model" in data
    assert "int8_quantized" in data["models"]

def test_switch_model_api():
    response = client.post("/api/models/switch", json={"model_key": "distilled_student"})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["active_model"]["key"] == "distilled_student"

    # Switch back to int8_quantized
    client.post("/api/models/switch", json={"model_key": "int8_quantized"})

def test_simulate_fall_api():
    response = client.post("/api/simulate-fall", json={"duration_sec": 1.5})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

def test_websocket_telemetry_flow():
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert "status" in data
        assert "anomaly_score" in data
        assert "fps" in data
        assert "active_model_key" in data

def test_websocket_video_stream():
    with client.websocket_connect("/ws/video") as websocket:
        frame_bytes = websocket.receive_bytes()
        assert len(frame_bytes) > 0
        # Kiểm tra header JPEG (FF D8)
        assert frame_bytes[0] == 0xFF
        assert frame_bytes[1] == 0xD8
