import asyncio
import json
from fastapi import WebSocket
from app.api.routers.metrics_collector import update_metrics, increment_fall_event


class ConnectionHub:
    """
    Trung tâm điều phối kết nối WebSocket đa kênh trên Backend:
    1. Nhận luồng video + telemetry từ Edge Device qua /ws/edge-feed/{device_id}
    2. Chuyển tiếp frame/lệnh điều khiển xuống Edge Device
    3. Phát luồng video, telemetry và cảnh báo tới Frontend Dashboard
    """

    def __init__(self):
        self.alert_subscribers: set[WebSocket] = set()
        self.latest_frames: dict[str, bytes] = {}
        self.latest_telemetry: dict[str, dict] = {}
        self.edge_connections: dict[str, WebSocket] = {}
        self.frame_events: dict[str, asyncio.Event] = {}

    def register_edge_feed(self, device_id: str, ws: WebSocket):
        self.edge_connections[device_id] = ws
        if device_id not in self.frame_events:
            self.frame_events[device_id] = asyncio.Event()

    def unregister_edge_feed(self, device_id: str):
        self.edge_connections.pop(device_id, None)

    def _resolve_target_device(self, device_id: str | None = None) -> str | None:
        if device_id and device_id in self.edge_connections:
            return device_id
        if self.edge_connections:
            return next(iter(self.edge_connections.keys()))
        return device_id

    async def send_command_to_edge(self, command: dict, device_id: str | None = None):
        targets = (
            [device_id]
            if device_id and device_id in self.edge_connections
            else list(self.edge_connections.keys())
        )
        msg = json.dumps(command)
        for dev_id in targets:
            ws = self.edge_connections.get(dev_id)
            if ws:
                try:
                    await ws.send_text(msg)
                except Exception:
                    self.edge_connections.pop(dev_id, None)

    async def forward_frame_to_edge(self, raw_jpeg: bytes, device_id: str | None = None) -> str | None:
        target = self._resolve_target_device(device_id)
        if not target:
            return None
        ws = self.edge_connections.get(target)
        if not ws:
            return None
        try:
            await ws.send_bytes(raw_jpeg)
            return target
        except Exception:
            self.edge_connections.pop(target, None)
            return None

    def update_edge_frame(self, device_id: str, frame_bytes: bytes, telemetry: dict | None = None):
        if frame_bytes:
            self.latest_frames[device_id] = frame_bytes
        if telemetry:
            self.latest_telemetry[device_id] = telemetry
            update_metrics(telemetry)
        evt = self.frame_events.get(device_id)
        if evt:
            evt.set()

    def get_edge_frame(self, device_id: str | None = None) -> bytes | None:
        if device_id and device_id in self.latest_frames:
            return self.latest_frames[device_id]
        if self.latest_frames:
            return next(iter(self.latest_frames.values()))
        return None

    def get_edge_telemetry(self, device_id: str | None = None) -> dict | None:
        if device_id and device_id in self.latest_telemetry:
            return self.latest_telemetry[device_id]
        if self.latest_telemetry:
            return next(iter(self.latest_telemetry.values()))
        return None

    async def register_alert_client(self, ws: WebSocket):
        await ws.accept()
        self.alert_subscribers.add(ws)

    def unregister_alert_client(self, ws: WebSocket):
        self.alert_subscribers.discard(ws)

    async def broadcast_alert(self, alert_payload: dict):
        """Phát tức thì gói tin cảnh báo té ngã tới toàn bộ Client Frontend."""
        device_id = alert_payload.get("device_id", "unknown")
        increment_fall_event(device_id)

        if not self.alert_subscribers:
            return

        message_str = json.dumps({
            "type": "NEW_FALL_ALERT",
            "data": alert_payload,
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
