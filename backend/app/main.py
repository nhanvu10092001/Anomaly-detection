import time
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from backend.app.core.config import settings
from backend.app.api.websocket_routes import router as ws_router

app = FastAPI(
    title=settings.PROJECT_NAME,
    openapi_url=f"{settings.API_V1_STR}/openapi.json"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ws_router)

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "timestamp": time.time()
    }

@app.get(f"{settings.API_V1_STR}/info")
def system_info():
    return {
        "project": settings.PROJECT_NAME,
        "sliding_window": settings.SLIDING_WINDOW_SIZE,
        "keypoints": settings.NUM_KEYPOINTS,
        "default_threshold": settings.ANOMALY_THRESHOLD
    }
