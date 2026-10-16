import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.core.logger import log
from app.core.config import settings
from app.infrastructure.ws_hub import ws_hub
from app.infrastructure import kafka_command_producer

router = APIRouter()


class SwitchModelRequest(BaseModel):
    model_key: str


def _publish_kafka_command(payload: dict):
    kafka_command_producer.publish(payload)


@router.get("/api/models")
def get_models():
    """Lấy thông tin các mô hình hiện có từ Telemetry của thiết bị Edge."""
    tel = ws_hub.get_edge_telemetry() or {}
    default_models = {
        "supervised_classifier": {
            "name": "Supervised 1D-CNN Classifier INT8 (ONNX Runtime)",
            "size_str": "94.7 KB",
            "threshold": settings.DEFAULT_THRESHOLD,
        },
        "pruned_student": {
            "name": "Pruned Student 1D-CNN AutoEncoder INT8 (ONNX Runtime)",
            "size_str": "43.0 KB",
            "threshold": 0.066803,
        },
    }
    return {
        "models": tel.get("available_models") or default_models,
        "active_model": {
            "key": tel.get("active_model_key", "supervised_classifier"),
            "name": tel.get("active_model_name", "Supervised 1D-CNN Classifier INT8 (ONNX Runtime)"),
            "size_str": tel.get("model_size", "94.7 KB"),
            "threshold": tel.get("threshold", settings.DEFAULT_THRESHOLD),
        },
    }


@router.post("/api/models/switch")
async def switch_model(req: SwitchModelRequest):
    """Gửi lệnh chuyển đổi nóng mô hình xuống thiết bị Edge."""
    cmd = {"command": "SWITCH_MODEL", "model": req.model_key}
    await ws_hub.send_command_to_edge(cmd)
    _publish_kafka_command(cmd)
    return {"success": True, "requested_model": req.model_key}


@router.websocket("/ws/edge-feed/{device_id}")
async def websocket_edge_feed(websocket: WebSocket, device_id: str):
    """Kênh nhận luồng ảnh JPEG gốc (Raw Frame 60 FPS On-Demand) và Telemetry (10 FPS kèm 17 keypoints) từ thiết bị Edge."""
    await websocket.accept()
    ws_hub.register_edge_feed(device_id, websocket)
    await ws_hub.sync_edge_streaming_state(device_id)
    log.info(f"-> [WS Edge Feed]: Thiết bị {device_id} đã kết nối (streaming={ws_hub.has_video_viewers(device_id)}).")
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                ws_hub.update_edge_frame(device_id, message["bytes"])
            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                    ws_hub.update_edge_frame(device_id, b"", data)
                except Exception:
                    pass
    except WebSocketDisconnect:
        log.info(f"-> [WS Edge Feed]: Thiết bị {device_id} đã ngắt kết nối.")
    except Exception as e:
        log.info(f"[WS Edge Feed Error]: {e}")
    finally:
        ws_hub.unregister_edge_feed(device_id)


@router.get("/api/video-feed")
async def mjpeg_video_feed(device_id: str | None = None):
    """Luồng video MJPEG chuẩn HTTP (60 FPS On-Demand)."""
    async def frame_generator():
        token = ws_hub.register_mjpeg_client(device_id)
        await ws_hub.sync_edge_streaming_state(device_id)
        try:
            while True:
                frame = ws_hub.get_edge_frame(device_id)
                if frame:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                    )
                await asyncio.sleep(1.0 / 60.0)
        finally:
            ws_hub.unregister_mjpeg_client(token)
            await ws_hub.sync_edge_streaming_state(device_id)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.websocket("/ws/video")
@router.websocket("/ws/video/{device_id}")
async def websocket_video_endpoint(websocket: WebSocket, device_id: str | None = None):
    """Truyền luồng Raw Frame JPEG 60 FPS Event-Driven từ Edge tới Frontend Client khi có kết nối."""
    await websocket.accept()
    q = ws_hub.register_video_client(websocket, device_id)
    await ws_hub.sync_edge_streaming_state(device_id)
    try:
        while True:
            edge_frame = await q.get()
            if edge_frame:
                await websocket.send_bytes(edge_frame)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.info(f"[WS Video Error]: {e}")
    finally:
        ws_hub.unregister_video_client(websocket)
        await ws_hub.sync_edge_streaming_state(device_id)


@router.websocket("/ws/alerts")
async def websocket_alerts_endpoint(websocket: WebSocket):
    """Kênh đẩy cảnh báo khẩn cấp từ Kafka Consumer tới Frontend."""
    await ws_hub.register_alert_client(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_hub.unregister_alert_client(websocket)


@router.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket, device_id: str | None = None):
    """Kênh song công truyền Telemetry Event-Driven (kèm 17 keypoints) tới Frontend và nhận lệnh điều khiển."""
    await ws_hub.register_alert_client(websocket)
    tel_queue = ws_hub.register_telemetry_client(websocket, device_id)

    async def receive_commands():
        try:
            while True:
                data = await websocket.receive_json()
                command = data.get("command")
                if command == "SWITCH_MODEL":
                    await ws_hub.send_command_to_edge(data, device_id=device_id)
                    _publish_kafka_command(data)
        except Exception:
            pass

    async def send_telemetry():
        try:
            while True:
                edge_tel = await tel_queue.get()
                if edge_tel:
                    await websocket.send_json(edge_tel)
        except Exception:
            pass

    receiver_task = asyncio.create_task(receive_commands())
    sender_task = asyncio.create_task(send_telemetry())

    try:
        _, pending = await asyncio.wait(
            [receiver_task, sender_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
    finally:
        ws_hub.unregister_telemetry_client(websocket)
        ws_hub.unregister_alert_client(websocket)
