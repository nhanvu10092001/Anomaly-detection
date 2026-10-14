import pytest
import time
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.db.session import init_db
from backend.app.infrastructure import kafka_worker
from backend.app.infrastructure.ws_hub import ws_hub

from httpx import AsyncClient, ASGITransport

@pytest.mark.anyio
async def test_kafka_alert_processing_and_db_save():
    # Khởi tạo bảng DB
    await init_db()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Giả lập nhận alert từ Kafka
        test_alert = {
            "event_id": f"test_evt_{int(time.time() * 1000)}",
            "device_id": "edge-device-test-01",
            "timestamp": time.time(),
            "event_type": "FALL_DETECTED",
            "anomaly_score": 0.145,
            "threshold": 0.023,
            "snapshot_url": "http://localhost:9000/fall-snapshots/test.jpg",
            "snapshot_key": "test.jpg",
            "model_used": "student_int8"
        }

        # Gọi hàm xử lý alert của worker
        await kafka_worker._process_alert(test_alert)

        # Kiểm tra API /api/events trả về sự kiện vừa lưu
        resp = await client.get("/api/events")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] >= 1
        found = any(e["event_id"] == test_alert["event_id"] for e in data["events"])
        assert found

        # Kiểm tra API /api/events/stats
        stats_resp = await client.get("/api/events/stats")
        assert stats_resp.status_code == 200
        stats = stats_resp.json()
        assert stats["total_falls"] >= 1

        # Kiểm tra API acknowledge
        ack_resp = await client.post(f"/api/events/{test_alert['event_id']}/acknowledge")
        assert ack_resp.status_code == 200
        assert ack_resp.json()["success"] is True
        assert ack_resp.json()["event"]["status"] == "RESOLVED"

def test_ws_hub_edge_frame_update():
    dummy_frame = b"\xff\xd8\xff\xe0test_jpeg_bytes"
    ws_hub.update_edge_frame("edge-device-01", dummy_frame, {"status": "NORMAL"})
    assert ws_hub.get_edge_frame("edge-device-01") == dummy_frame
