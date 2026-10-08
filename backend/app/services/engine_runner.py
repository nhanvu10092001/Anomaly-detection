from backend.app.core.logger import log
import asyncio
from backend.app.core.config import settings
from backend.app.engine.pipeline import pipeline
from backend.app.infrastructure.ws_hub import ws_hub

class EngineRunner:
    def __init__(self):
        self.running = False
        self.task = None

    def start(self):
        self.running = True
        self.task = asyncio.create_task(self._run_loop())

    def stop(self):
        self.running = False
        if self.task:
            self.task.cancel()

    async def _run_loop(self):
        log.info("-> [Engine Runner]: Khởi chạy Local AI Inference Engine Background Task...")
        while self.running:
            try:
                # Nếu không có edge frame, local pipeline sẽ tự động xử lý
                edge_frame = ws_hub.get_edge_frame("edge-device-01")
                if edge_frame is None:
                    jpeg_bytes, telemetry = pipeline.process_frame()
                    ws_hub.update_edge_frame("local-sim", jpeg_bytes, telemetry)
                await asyncio.sleep(settings.FRAME_INTERVAL_SEC)
            except asyncio.CancelledError:
                break
            except Exception as e:
                log.info(f"[Engine Runner Error]: {e}")
                await asyncio.sleep(1)

engine_runner = EngineRunner()
