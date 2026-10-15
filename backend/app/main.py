import asyncio
import time
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from prometheus_fastapi_instrumentator import Instrumentator

from app.core.logger import log
from app.core.config import settings
from app.db.session import init_db
from app.infrastructure import kafka_worker, kafka_command_producer
from app.api.routers.websockets import router as ws_router
from app.api.routers.events import router as event_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_db()
        log.info("✓ [Database]: Đã khởi tạo schema bảng fall_events thành công.")
    except Exception as e:
        log.info(f"[Database Init Warning]: {e}")

    loop = asyncio.get_running_loop()
    kafka_worker.start(loop)

    yield

    kafka_worker.stop()
    kafka_command_producer.close()


app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json",
    lifespan=lifespan,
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
        "kafka_connected": kafka_worker.running,
    }


@app.get(f"{settings.API_V1_STR}/info")
def system_info():
    return {
        "project": settings.PROJECT_NAME,
        "default_threshold": settings.DEFAULT_THRESHOLD,
        "kafka_topic_alerts": settings.KAFKA_TOPIC_ALERTS,
        "minio_bucket": settings.MINIO_BUCKET,
    }


Instrumentator().instrument(app).expose(app, endpoint="/metrics")
