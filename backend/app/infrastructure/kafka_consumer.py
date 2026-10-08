from backend.app.core.logger import log
import asyncio
import json
import logging
import threading
import time
import base64
import io
from datetime import timedelta
from kafka import KafkaConsumer
from sqlalchemy import select
from minio import Minio

from backend.app.core.config import settings
from backend.app.infrastructure.ws_hub import ws_hub
from backend.app.db.session import AsyncSessionLocal
from backend.app.db.models import FallEvent

logger = logging.getLogger("KafkaAlertConsumer")

class KafkaAlertConsumerWorker:
    """
    Background Worker chạy liên tục:
    1. Đọc message từ Kafka topic 'aiot.alerts'.
    2. Lưu bản ghi sự cố vào PostgreSQL Database (bảng fall_events).
    3. Đẩy thông báo khẩn cấp realtime tới Frontend qua WebSocket.
    """
    def __init__(self):
        self.running = False
        self.thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.minio_client = None
        
        try:
            self.minio_client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=False
            )
            if not self.minio_client.bucket_exists(settings.MINIO_BUCKET):
                self.minio_client.make_bucket(settings.MINIO_BUCKET)
        except Exception as e:
            logger.error(f"[MinIO Init Error]: {e}")

    def start(self, loop: asyncio.AbstractEventLoop):
        self.running = True
        self.loop = loop
        self.thread = threading.Thread(target=self._run_consumer, daemon=True)
        self.thread.start()
        logger.info(f"-> [Kafka Consumer Worker] Đã khởi chạy lắng nghe topic '{settings.KAFKA_TOPIC_ALERTS}'...")

    def stop(self):
        self.running = False
        logger.info("-> [Kafka Consumer Worker] Đang dừng worker...")

    def _run_consumer(self):
        consumer = None
        while self.running:
            try:
                if consumer is None:
                    consumer = KafkaConsumer(
                        settings.KAFKA_TOPIC_ALERTS,
                        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
                        group_id=settings.KAFKA_GROUP_ID,
                        auto_offset_reset="latest",
                        enable_auto_commit=True,
                        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                        consumer_timeout_ms=1000
                    )
                    logger.info(f"✓ [Kafka Consumer] Đã kết nối thành công tới Kafka tại {settings.KAFKA_BOOTSTRAP_SERVERS}")

                for message in consumer:
                    if not self.running:
                        break
                    alert_data = message.value
                    logger.info(f"🚨 [KAFKA CONSUMED ALERT]: Device={alert_data.get('device_id')}, Score={alert_data.get('anomaly_score')}")

                    # Thực thi lưu DB và bắn WebSocket trên asyncio event loop chính
                    if self.loop and self.loop.is_running():
                        asyncio.run_coroutine_threadsafe(self._process_alert(alert_data), self.loop)

            except Exception as e:
                logger.warning(f"[Kafka Consumer Warning]: Không thể kết nối Kafka ({e}), thử lại sau 3s...")
                consumer = None
                time.sleep(3)

        if consumer:
            try:
                consumer.close()
            except Exception:
                pass

    async def _process_alert(self, alert: dict):
        """Lưu ảnh vào MinIO, lưu DB và broadcast ra WebSocket."""
        # 0. Upload ảnh lên MinIO (nếu có base64) và gen presigned URL
        snapshot_url = alert.get("snapshot_url", "")
        if "image_base64" in alert and self.minio_client:
            try:
                image_bytes = base64.b64decode(alert["image_base64"])
                snapshot_name = alert.get("snapshot_key") or f"fall_{int(time.time())}.jpg"
                
                self.minio_client.put_object(
                    bucket_name=settings.MINIO_BUCKET,
                    object_name=snapshot_name,
                    data=io.BytesIO(image_bytes),
                    length=len(image_bytes),
                    content_type="image/jpeg"
                )
                
                # Tạo presigned URL có giá trị trong 7 ngày
                snapshot_url = self.minio_client.presigned_get_object(
                    bucket_name=settings.MINIO_BUCKET,
                    object_name=snapshot_name,
                    expires=timedelta(days=7)
                )
                
                # Ghi đè url trong dict để lưu DB và gửi cho FE
                alert["snapshot_url"] = snapshot_url
                logger.info(f"✓ [MinIO] Uploaded & Gen presigned URL: {snapshot_url.split('?')[0]}...")
                
                # Xóa base64 khỏi payload để tránh nặng khi gửi qua WebSocket
                del alert["image_base64"]
            except Exception as e:
                logger.error(f"[MinIO Error]: {e}")

        # 1. Lưu vào Database
        try:
            async with AsyncSessionLocal() as session:
                # Kiểm tra tránh duplicate event_id
                event_id = alert.get("event_id") or f"evt_{alert.get('device_id')}_{int(alert.get('timestamp', time.time()))}"
                existing = await session.execute(select(FallEvent).where(FallEvent.event_id == event_id))
                if not existing.scalar_one_or_none():
                    fall_event = FallEvent(
                        event_id=event_id,
                        device_id=alert.get("device_id", "edge-device-01"),
                        timestamp=float(alert.get("timestamp", time.time())),
                        anomaly_score=float(alert.get("anomaly_score", 0.0)),
                        threshold=float(alert.get("threshold", settings.ANOMALY_THRESHOLD)),
                        snapshot_url=snapshot_url,
                        snapshot_key=alert.get("snapshot_key", ""),
                        model_used=alert.get("model_used", "student_int8"),
                        status="UNRESOLVED"
                    )
                    session.add(fall_event)
                    await session.commit()
                    logger.info(f"✓ [DB Saved]: Đã lưu sự cố {event_id} vào bảng fall_events.")
        except Exception as e:
            logger.error(f"[DB Save Error]: {e}")

        # 2. Đẩy Realtime tới Frontend qua WebSocket
        try:
            await ws_hub.broadcast_alert(alert)
        except Exception as e:
            logger.error(f"[WS Broadcast Error]: {e}")

kafka_worker = KafkaAlertConsumerWorker()
