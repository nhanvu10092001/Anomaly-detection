from backend.app.core.logger import log
import asyncio
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from backend.app.core.config import settings
from backend.app.db.session import init_db
from backend.app.infrastructure import kafka_worker
from backend.app.api.routers.websockets import router as ws_router
from backend.app.api.routers.events import router as event_router
from backend.app.services.engine_runner import engine_runner

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Khởi tạo Database Tables (nếu chưa có)
    try:
        await init_db()
        log.info("✓ [Database]: Đã khởi tạo schema bảng fall_events thành công.")
    except Exception as e:
        log.info(f"[Database Init Warning]: {e}")

    # 2. Khởi chạy Kafka Alert Consumer Background Worker
    loop = asyncio.get_running_loop()
    kafka_worker.start(loop)

    # 3. Khởi chạy Local Engine Runner
    engine_runner.start()

    yield

    # 4. Dọn dẹp tài nguyên khi dừng server
    kafka_worker.stop()
    engine_runner.stop()

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ws_router)
app.include_router(event_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "kafka_connected": kafka_worker.running
    }

@app.get(f"{settings.API_V1_STR}/info")
def system_info():
    return {
        "project": settings.PROJECT_NAME,
        "sliding_window": settings.SLIDING_WINDOW_SIZE,
        "keypoints": settings.NUM_KEYPOINTS,
        "default_threshold": settings.ANOMALY_THRESHOLD,
        "kafka_topic_alerts": settings.KAFKA_TOPIC_ALERTS,
        "minio_bucket": settings.MINIO_BUCKET
    }

# Initialize Prometheus Instrumentator
Instrumentator().instrument(app).expose(app, endpoint="/metrics")
