from backend.app.api.routers.metrics_collector import update_metrics, increment_fall_event
from backend.app.core.logger import log
import asyncio
import json
import time
from fastapi import WebSocket

class ConnectionHub:
    """
    Trung tâm điều phối kết nối WebSocket đa kênh:
    1. Nhận luồng video từ Edge Device qua /ws/edge-feed/{device_id}
    2. Phát luồng video tới Frontend qua /ws/video
    3. Nhận event từ Kafka Consumer và bắn cảnh báo tức thì tới Frontend qua /ws/alerts
    """
    def __init__(self):
        # Lưu các kết nối xem video
        self.video_subscribers: set[WebSocket] = set()
        # Lưu các kết nối nhận cảnh báo / telemetry
        self.alert_subscribers: set[WebSocket] = set()
        # Lưu trữ frame JPEG mới nhất của từng Edge Device
        self.latest_frames: dict[str, bytes] = {}
        self.latest_telemetry: dict[str, dict] = {}
        self.edge_connections: dict[str, WebSocket] = {}
        self.lock = asyncio.Lock()

    # --- Quản lý luồng Video từ Edge ---
    def register_edge_feed(self, device_id: str, ws: WebSocket):
        self.edge_connections[device_id] = ws

    def unregister_edge_feed(self, device_id: str):
        self.edge_connections.pop(device_id, None)

    async def send_command_to_edge(self, device_id: str, command: dict):
        ws = self.edge_connections.get(device_id)
        if ws:
            try:
                await ws.send_text(json.dumps(command))
            except Exception:
                self.edge_connections.pop(device_id, None)

    def update_edge_frame(self, device_id: str, frame_bytes: bytes, telemetry: dict | None = None):
        self.latest_frames[device_id] = frame_bytes
        if telemetry:
            self.latest_telemetry[device_id] = telemetry
            update_metrics(telemetry)

    def get_edge_frame(self, device_id: str = "edge-device-01") -> bytes | None:
        return self.latest_frames.get(device_id)

    # --- Quản lý Client xem Video ---
    async def register_video_client(self, ws: WebSocket):
        await ws.accept()
        self.video_subscribers.add(ws)

    def unregister_video_client(self, ws: WebSocket):
        self.video_subscribers.discard(ws)

    # --- Quản lý Client nhận Alerts / Telemetry ---
    async def register_alert_client(self, ws: WebSocket):
        await ws.accept()
        self.alert_subscribers.add(ws)

    def unregister_alert_client(self, ws: WebSocket):
        self.alert_subscribers.discard(ws)

    # --- Broadcast Event từ Kafka Consumer tới Frontend ---
    async def broadcast_alert(self, alert_payload: dict):
        """Bắn ngay lập tức gói tin cảnh báo té ngã tới toàn bộ Client Frontend."""
        if not self.alert_subscribers:
            return

        device_id = alert_payload.get("device_id", "unknown")
        increment_fall_event(device_id)
        message_str = json.dumps({
            "type": "NEW_FALL_ALERT",
            "data": alert_payload
        })

        disconnected = set()
        for client in self.alert_subscribers:
            try:
                await client.send_text(message_str)
            except Exception:
                disconnected.add(client)

        for client in disconnected:
            self.alert_subscribers.discard(client)

            return

        device_id = alert_payload.get("device_id", "unknown")
        increment_fall_event(device_id)
        message_str = json.dumps({
            "type": "TELEMETRY_UPDATE",
            "data": telemetry_payload
        })

        disconnected = set()
        for client in self.alert_subscribers:
            try:
                await client.send_text(message_str)
            except Exception:
                disconnected.add(client)

        for client in disconnected:
            self.alert_subscribers.discard(client)

ws_hub = ConnectionHub()
