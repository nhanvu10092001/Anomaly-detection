from backend.app.core.logger import log
import asyncio
import json
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel
from backend.app.core.config import settings
from backend.app.core.model_manager import model_manager
from backend.app.infrastructure.ws_hub import ws_hub
from backend.app.engine.pipeline import pipeline

router = APIRouter()

class SwitchModelRequest(BaseModel):
    model_key: str

class SimulateFallRequest(BaseModel):
    duration_sec: float = 3.0

@router.get("/api/models")
def get_models():
    """Lấy danh sách các mô hình có sẵn và mô hình đang kích hoạt."""
    return {
        "models": model_manager.AVAILABLE_MODELS,
        "active_model": model_manager.get_model_info()
    }

@router.post("/api/models/switch")
def switch_model(req: SwitchModelRequest):
    """API hoán đổi nóng mô hình khi đang chạy."""
    try:
        model_manager.load_model(req.model_key)
        return {
            "success": True,
            "active_model": model_manager.get_model_info()
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/api/simulate-fall")
async def simulate_fall(req: SimulateFallRequest):
    """API kích hoạt sự kiện té ngã giả lập để test chuông cảnh báo."""
    pipeline.trigger_fall_simulation(req.duration_sec)
    for dev_id in list(ws_hub.edge_connections.keys()):
        await ws_hub.send_command_to_edge(dev_id, {"command": "TRIGGER_FALL", "duration_sec": req.duration_sec})
    
    try:
        from kafka import KafkaProducer
        producer = KafkaProducer(
            bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
            value_serializer=lambda v: json.dumps(v).encode("utf-8")
        )
        producer.send("aiot.commands", {"command": "TRIGGER_FALL", "duration_sec": req.duration_sec})
        producer.flush(timeout=2)
    except Exception:
        pass

    return {
        "success": True,
        "message": f"Kích hoạt mô phỏng té ngã trong {req.duration_sec}s"
    }

@router.websocket("/ws/edge-feed/{device_id}")
async def websocket_edge_feed(websocket: WebSocket, device_id: str):
    """
    Kênh nhận stream từ Edge Device:
    Edge Device gửi mảng nhị phân JPEG và thông tin telemetry lên Backend để relay tới Frontend.
    """
    await websocket.accept()
    ws_hub.register_edge_feed(device_id, websocket)
    log.info(f"-> [WS Edge Feed]: Thiết bị {device_id} đã kết nối phát luồng video.")
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                ws_hub.update_edge_frame(device_id, message["bytes"])
            elif "text" in message and message["text"]:
                try:
                    data = json.loads(message["text"])
                    current_frame = ws_hub.get_edge_frame(device_id) or b""
                    ws_hub.update_edge_frame(device_id, current_frame, data)
                except Exception:
                    pass
    except WebSocketDisconnect:
        log.info(f"-> [WS Edge Feed]: Thiết bị {device_id} đã ngắt kết nối phát luồng.")
    except Exception as e:
        log.info(f"[WS Edge Feed Error]: {e}")
    finally:
        ws_hub.unregister_edge_feed(device_id)

@router.get("/api/video-feed")
async def mjpeg_video_feed(device_id: str = "edge-device-01"):
    """
    Kênh luồng video MJPEG chuẩn (Universal HTTP Streaming):
    Có thể nhúng trực tiếp vào thẻ <img src="..."> mà không lo lỗi giải mã blob hay WebSocket.
    """
    async def frame_generator():
        while True:
            frame = ws_hub.get_edge_frame(device_id)
            if frame is None:
                continue
                frame = ws_hub.get_edge_frame("local-sim")
            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n")
            await asyncio.sleep(settings.FRAME_INTERVAL_SEC)

    from fastapi.responses import StreamingResponse
    return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

@router.websocket("/ws/webcam-feed")
async def websocket_webcam_feed(websocket: WebSocket):
    """
    Kênh tiếp nhận frame trực tiếp từ Webcam trình duyệt của người dùng:
    - Frontend gửi mảng byte ảnh JPEG từ webcam laptop.
    - AI Pipeline (YOLOv8-pose + Student INT8 ONNX) chạy trực tiếp trên frame webcam.
    - Trả về frame JPEG đã vẽ khung xương và thông số telemetry cho frontend.
    """
    await websocket.accept()
    import cv2
    import numpy as np
    import time
    import base64
    from backend.app.infrastructure.kafka_consumer import kafka_worker

    last_alert_time = 0
    try:
        while True:
            message = await websocket.receive()
            if "bytes" in message and message["bytes"]:
                raw_bytes = message["bytes"]
                nparr = np.frombuffer(raw_bytes, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is not None:
                    out_jpeg, tel = pipeline.process_external_frame(frame)
                    await websocket.send_bytes(out_jpeg)
                    await websocket.send_json(tel)

                    if tel.get("status") == "FALL_DETECTED":
                        now = time.time()
                        if now - last_alert_time > 5.0:
                            last_alert_time = now
                            event_id = f"evt_webcam_{int(now * 1000)}"
                            alert_payload = {
                                "event_id": event_id,
                                "device_id": "webcam-local",
                                "timestamp": now,
                                "event_type": "FALL_DETECTED",
                                "anomaly_score": tel.get("anomaly_score", 0.0),
                                "threshold": tel.get("threshold", 0.0),
                                "snapshot_url": "",
                                "snapshot_key": f"{event_id}.jpg",
                                "model_used": tel.get("active_model_name", "unknown"),
                                "image_base64": base64.b64encode(out_jpeg).decode("utf-8")
                            }
                            # Lưu vào DB & Push sang /ws/alerts
                            await kafka_worker._process_alert(alert_payload)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.info(f"[WS Webcam Feed Error]: {e}")

@router.websocket("/ws/video")
@router.websocket("/ws/video/{device_id}")
async def websocket_video_endpoint(websocket: WebSocket, device_id: str = "edge-device-01"):
    """
    Kênh 1: WebSocket Video Stream tới Frontend Client
    - Nếu có Edge Device đang phát luồng: Chuyển tiếp (Relay) frame thực tế từ Edge Device.
    - Nếu chưa có Edge Device: Fallback chạy pipeline video mô phỏng cục bộ.
    """
    await websocket.accept()
    try:
        while True:
            edge_frame = ws_hub.get_edge_frame(device_id)
            if edge_frame is not None:
                await websocket.send_bytes(edge_frame)
            else:
                jpeg_bytes = ws_hub.get_edge_frame("local-sim")
                if jpeg_bytes:
                    await websocket.send_bytes(jpeg_bytes)
            # 10 FPS
            await asyncio.sleep(settings.FRAME_INTERVAL_SEC)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        log.info(f"[WS Video Error]: {e}")

@router.websocket("/ws/alerts")
async def websocket_alerts_endpoint(websocket: WebSocket):
    """
    Kênh chuyên dụng nhận sự cố khẩn cấp (Push Alerts từ Kafka Consumer tới Frontend).
    """
    await ws_hub.register_alert_client(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        ws_hub.unregister_alert_client(websocket)

@router.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket, device_id: str = "edge-device-01"):
    """
    Kênh 2: WebSocket Telemetry & Control (Song công Full-Duplex)
    - Nhận lệnh điều khiển từ Frontend
    - Gửi telemetry thực tế từ Edge (nếu có) hoặc pipeline cục bộ
    - Đồng thời nhận cảnh báo té ngã từ Kafka
    """
    await ws_hub.register_alert_client(websocket)

    async def receive_commands():
        try:
            while True:
                data = await websocket.receive_json()
                command = data.get("command")
                if command == "SWITCH_MODEL":
                    target_model = data.get("model")
                    if target_model:
                        model_manager.load_model(target_model)
                elif command == "SIMULATE_FALL":
                    duration = float(data.get("duration", 3.0))
                    pipeline.trigger_fall_simulation(duration)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    async def send_telemetry():
        last_tel = None
        try:
            while True:
                # Ưu tiên telemetry từ Edge Device
                edge_tel = ws_hub.latest_telemetry.get(device_id)
                if edge_tel:
                    await websocket.send_json(edge_tel)
                elif last_tel:
                    await websocket.send_json(last_tel)
                else:
                    telemetry = ws_hub.latest_telemetry.get("local-sim")
                    last_tel = telemetry
                    await websocket.send_json(telemetry)
                await asyncio.sleep(settings.FRAME_INTERVAL_SEC)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    receiver_task = asyncio.create_task(receive_commands())
    sender_task = asyncio.create_task(send_telemetry())

    try:
        done, pending = await asyncio.wait(
            [receiver_task, sender_task],
            return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
    finally:
        ws_hub.unregister_alert_client(websocket)
