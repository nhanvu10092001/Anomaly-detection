import asyncio
from fastapi import APIRouter, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel
from backend.app.core.model_manager import model_manager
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
def simulate_fall(req: SimulateFallRequest):
    """API kích hoạt sự kiện té ngã giả lập để test chuông cảnh báo."""
    pipeline.trigger_fall_simulation(req.duration_sec)
    return {
        "success": True,
        "message": f"Kích hoạt mô phỏng té ngã trong {req.duration_sec}s"
    }

@router.websocket("/ws/video")
async def websocket_video_endpoint(websocket: WebSocket):
    """
    Kênh 1: WebSocket Video Stream
    Truyền chuỗi nhị phân ảnh JPEG (Binary Frame) theo thời gian thực tới Client Canvas.
    """
    await websocket.accept()
    try:
        while True:
            jpeg_bytes, _ = pipeline.process_frame()
            await websocket.send_bytes(jpeg_bytes)
            # Giới hạn nhịp truyền khoảng 25-30 FPS để bảo vệ băng thông
            await asyncio.sleep(0.035)
    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"[WS Video Error]: {e}")

@router.websocket("/ws/telemetry")
async def websocket_telemetry_endpoint(websocket: WebSocket):
    """
    Kênh 2: WebSocket Telemetry & Control (Song công Full-Duplex)
    - Gửi liên tục gói tin JSON metrics (FPS, Latency, Anomaly Score, Status)
    - Nhận lệnh điều khiển từ Frontend (Đổi mô hình, kích hoạt ngã)
    """
    await websocket.accept()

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
        try:
            while True:
                _, telemetry = pipeline.process_frame()
                await websocket.send_json(telemetry)
                # Tần số gửi telemetry 15-20 Hz
                await asyncio.sleep(0.05)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass

    # Chạy đồng thời cả 2 tác vụ gửi số liệu và nhận lệnh
    receiver_task = asyncio.create_task(receive_commands())
    sender_task = asyncio.create_task(send_telemetry())

    done, pending = await asyncio.wait(
        [receiver_task, sender_task],
        return_when=asyncio.FIRST_COMPLETED
    )
    for task in pending:
        task.cancel()
