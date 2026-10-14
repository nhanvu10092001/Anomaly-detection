from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.infrastructure.ws_hub import ws_hub

client = TestClient(app)

def test_get_models_list():
    response = client.get("/api/models")
    assert response.status_code == 200
    data = response.json()
    assert "models" in data
    assert "active_model" in data
    assert "supervised_classifier" in data["models"] or "pruned_student" in data["models"]

def test_switch_model_api():
    response = client.post("/api/models/switch", json={"model_key": "pruned_student"})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["active_model"]["key"] == "pruned_student"

    # Switch back to supervised_classifier
    client.post("/api/models/switch", json={"model_key": "supervised_classifier"})

def test_simulate_fall_api():
    response = client.post("/api/simulate-fall", json={"duration_sec": 1.5})
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True

def test_websocket_telemetry_flow():
    # Pre-populate telemetry in ws_hub for deterministic testing
    mock_tel = {
        "status": "NORMAL",
        "anomaly_score": 0.05,
        "fps": 10.0,
        "active_model_key": "supervised_classifier"
    }
    ws_hub.latest_telemetry["edge-device-01"] = mock_tel
    with client.websocket_connect("/ws/telemetry") as websocket:
        data = websocket.receive_json()
        assert "status" in data
        assert "anomaly_score" in data
        assert "fps" in data
        assert "active_model_key" in data

def test_websocket_video_stream():
    # Pre-populate frame in ws_hub with JPEG header (FF D8)
    dummy_jpeg = b"\xff\xd8\xff\xe0test_frame_bytes"
    ws_hub.update_edge_frame("edge-device-01", dummy_jpeg)
    with client.websocket_connect("/ws/video") as websocket:
        frame_bytes = websocket.receive_bytes()
        assert len(frame_bytes) > 0
        # Kiểm tra header JPEG (FF D8)
        assert frame_bytes[0] == 0xFF
        assert frame_bytes[1] == 0xD8
