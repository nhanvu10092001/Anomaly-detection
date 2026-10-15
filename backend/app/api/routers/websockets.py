import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from app.core.logger import log
from app.core.config import settings
from app.infrastructure.ws_hub import ws_hub

router = APIRouter()


class SwitchModelRequest(BaseModel):
    model_key: str


class SimulateFallRequest(BaseModel):
    duration_sec: float = 3.0


def _publish_kafka_command(payload: dict):
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        producer.send(settings.KAFKA_TOPIC_COMMANDS, payload)
        producer.flush(timeout=2)
        producer.close()
    except Exception:
        pass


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


@router.post("/api/simulate-fall")
async def simulate_fall(req: SimulateFallRequest):
    """Kích hoạt kịch bản té ngã giả lập trên thiết bị Edge."""
    cmd = {"command": "TRIGGER_FALL", "duration_sec": req.duration_sec}
    await ws_hub.send_command_to_edge(cmd)
    _publish_kafka_command(cmd)
    return {
        "success": True,
        "message": f"Đã gửi lệnh mô phỏng té ngã ({req.duration_sec}s) xuống thiết bị Edge",
    }


@router.websocket("/ws/edge-feed/{device_id}")
async def websocket_edge_feed(websocket: WebSocket, device_id: str):
    """Kênh nhận luồng ảnh JPEG đã suy luận và telemetry từ thiết bị Edge."""
    await websocket.accept()
    ws_hub.register_edge_feed(device_id, websocket)
    log.info(f"-> [WS Edge Feed]: Thiết bị {device_id} đã kết nối.")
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
    """Luồng video MJPEG chuẩn HTTP."""
    async def frame_generator():
        while True:
            frame = ws_hub.get_edge_frame(device_id)
            if frame:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
                )
            await asyncio.sleep(settings.FRAME_INTERVAL_SEC)

    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")


@router.websocket("/ws/webcam-feed")
async def websocket_webcam_feed(websocket: WebSocket):
    """
    Kênh chuyển tiếp (Relay) giữa Webcam trình duyệt và Edge AI Engine:
    - Nhận ảnh JPEG từ trình duyệt, đẩy xuống Edge để suy luận qua 3 tầng.
    - Trả về frame đã vẽ skeleton và telemetry từ Edge cho trình duyệt.
    """
    await websocket.accept()
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                target_dev = await ws_hub.forward_frame_to_edge(message["bytes"])
                if target_dev and target_dev in ws_hub.frame_events:
                    evt = ws_hub.frame_events[target_dev]
                    evt.clear()
                    try:
                        await asyncio.wait_for(evt.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass

                out_jpeg = ws_hub.get_edge_frame(target_dev)
                tel = ws_hub.get_edge_telemetry(target_dev)
                if out_jpeg:
                    await websocket.send_bytes(out_jpeg)
                if tel:
                    await websocket.send_json(tel)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.info(f"[WS Webcam Relay Error]: {e}")


@router.websocket("/ws/video")
@router.websocket("/ws/video/{device_id}")
async def websocket_video_endpoint(websocket: WebSocket, device_id: str | None = None):
    """Truyền luồng frame JPEG từ Edge tới Frontend Client."""
    await websocket.accept()
    try:
        while True:
            edge_frame = ws_hub.get_edge_frame(device_id)
            if edge_frame:
                await websocket.send_bytes(edge_frame)
            await asyncio.sleep(settings.FRAME_INTERVAL_SEC)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.info(f"[WS Video Error]: {e}")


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
    """Kênh song công truyền Telemetry từ Edge tới Frontend và nhận lệnh điều khiển."""
    await ws_hub.register_alert_client(websocket)

    async def receive_commands():
        try:
            while True:
                data = await websocket.receive_json()
                command = data.get("command")
                if command in ("SWITCH_MODEL", "SIMULATE_FALL", "TRIGGER_FALL"):
                    await ws_hub.send_command_to_edge(data, device_id=device_id)
                    _publish_kafka_command(data)
        except Exception:
            pass

    async def send_telemetry():
        try:
            while True:
                edge_tel = ws_hub.get_edge_telemetry(device_id)
                if edge_tel:
                    await websocket.send_json(edge_tel)
                await asyncio.sleep(settings.FRAME_INTERVAL_SEC)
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
        ws_hub.unregister_alert_client(websocket)
