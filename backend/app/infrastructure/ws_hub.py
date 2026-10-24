import asyncio
import json
from fastapi import WebSocket
from app.api.routers.metrics_collector import update_metrics, increment_fall_event


def _push_drop_oldest(q: asyncio.Queue, item) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    try:
        q.put_nowait(item)
    except asyncio.QueueFull:
        pass


class ConnectionHub:
    """
    Trung tâm điều phối kết nối WebSocket đa kênh Event-Driven (Pub/Sub) trên Backend:
    1. Nhận luồng Raw Video + Telemetry (kèm 17 keypoints) từ Edge Device qua /ws/edge-feed/{device_id}
    2. Phân phối (Broadcast) tức thì qua hàng đợi asyncio.Queue riêng cho từng Viewer Client (Drop-Oldest Backpressure)
    3. Chuyển tiếp lệnh điều khiển (SWITCH_MODEL, TRIGGER_FALL) xuống Edge Device
    """

    def __init__(self):
        self.alert_subscribers: set[WebSocket] = set()
        self.video_subscribers: dict[WebSocket, tuple[str | None, asyncio.Queue[bytes]]] = {}
        self.mjpeg_subscribers: dict[object, str | None] = {}
        self.telemetry_subscribers: dict[WebSocket, tuple[str | None, asyncio.Queue[dict]]] = {}
        self.latest_frames: dict[str, bytes] = {}
        self.latest_telemetry: dict[str, dict] = {}
        self.edge_connections: dict[str, WebSocket] = {}

    def register_edge_feed(self, device_id: str, ws: WebSocket):
        self.edge_connections[device_id] = ws

    def unregister_edge_feed(self, device_id: str):
        self.edge_connections.pop(device_id, None)
        self.latest_frames.pop(device_id, None)

    def has_video_viewers(self, device_id: str | None = None) -> bool:
        for _, (sub_dev, _) in self.video_subscribers.items():
            if sub_dev is None or device_id is None or sub_dev == device_id:
                return True
        for _, sub_dev in self.mjpeg_subscribers.items():
            if sub_dev is None or device_id is None or sub_dev == device_id:
                return True
        for _, (sub_dev, _) in self.telemetry_subscribers.items():
            if sub_dev is None or device_id is None or sub_dev == device_id:
                return True
        return False

    async def sync_edge_streaming_state(self, device_id: str | None = None):
        """Đồng bộ trạng thái BẬT/TẮT stream 60 FPS xuống thiết bị Edge dựa trên số lượng FE Viewer."""
        targets = (
            [device_id]
            if device_id and device_id in self.edge_connections
            else list(self.edge_connections.keys())
        )
        for dev_id in targets:
            enabled = self.has_video_viewers(dev_id)
            if not enabled:
                self.latest_frames.pop(dev_id, None)
            ws = self.edge_connections.get(dev_id)
            if ws:
                try:
                    await ws.send_text(json.dumps({"command": "SET_STREAMING", "enabled": enabled}))
                except Exception:
                    self.edge_connections.pop(dev_id, None)

    def register_video_client(self, ws: WebSocket, device_id: str | None = None) -> asyncio.Queue[bytes]:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=2)
        self.video_subscribers[ws] = (device_id, q)
        initial = self.get_edge_frame(device_id)
        if initial:
            _push_drop_oldest(q, initial)
        return q

    def unregister_video_client(self, ws: WebSocket):
        self.video_subscribers.pop(ws, None)

    def register_mjpeg_client(self, device_id: str | None = None) -> object:
        token = object()
        self.mjpeg_subscribers[token] = device_id
        return token

    def unregister_mjpeg_client(self, token: object):
        self.mjpeg_subscribers.pop(token, None)

    def register_telemetry_client(self, ws: WebSocket, device_id: str | None = None) -> asyncio.Queue[dict]:
        q: asyncio.Queue[dict] = asyncio.Queue(maxsize=2)
        self.telemetry_subscribers[ws] = (device_id, q)
        initial = self.get_edge_telemetry(device_id)
        if initial:
            _push_drop_oldest(q, initial)
        return q

    def unregister_telemetry_client(self, ws: WebSocket):
        self.telemetry_subscribers.pop(ws, None)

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

    def update_edge_frame(self, device_id: str, frame_bytes: bytes, telemetry: dict | None = None):
        if frame_bytes:
            self.latest_frames[device_id] = frame_bytes
            for _, (sub_dev, q) in list(self.video_subscribers.items()):
                if sub_dev is None or sub_dev == device_id:
                    _push_drop_oldest(q, frame_bytes)

        if telemetry:
            self.latest_telemetry[device_id] = telemetry
            update_metrics(telemetry)
            for _, (sub_dev, q) in list(self.telemetry_subscribers.items()):
                if sub_dev is None or sub_dev == device_id:
                    _push_drop_oldest(q, telemetry)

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
