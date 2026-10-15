from app.core.logger import log
import asyncio
import logging
import threading
import time
import base64
from typing import Callable
from sqlalchemy import select

from app.db.models import FallEvent

logger = logging.getLogger("KafkaAlertConsumer")


class KafkaAlertConsumerWorker:
    """
    Background Worker chạy liên tục:
    1. Đọc message từ Kafka topic 'aiot.alerts' (theo mẫu Claim-Check nhẹ).
    2. Lưu bản ghi sự cố vào PostgreSQL/SQLite Database (bảng fall_events).
    3. Đẩy thông báo khẩn cấp realtime tới Frontend qua WebSocket.
    """

    def __init__(
        self,
        minio_client,
        minio_bucket: str,
        consumer_factory: Callable,
        db_session_factory: Callable,
        ws_broadcaster,
        default_threshold: float,
        snapshot_saver: Callable[[str, bytes], str] | None = None,
    ):
        self.running = False
        self.thread: threading.Thread | None = None
        self.loop: asyncio.AbstractEventLoop | None = None

        self.minio_client = minio_client
        self.minio_bucket = minio_bucket
        self.consumer_factory = consumer_factory
        self.db_session_factory = db_session_factory
        self.ws_broadcaster = ws_broadcaster
        self.default_threshold = default_threshold
        self.snapshot_saver = snapshot_saver

    def start(self, loop: asyncio.AbstractEventLoop):
        self.running = True
        self.loop = loop
        self.thread = threading.Thread(target=self._run_consumer, daemon=True)
        self.thread.start()
        logger.info("-> [Kafka Consumer Worker] Đã khởi chạy lắng nghe alerts...")

    def stop(self):
        self.running = False
        logger.info("-> [Kafka Consumer Worker] Đang dừng worker...")

    def _run_consumer(self):
        if self.minio_client:
            try:
                if not self.minio_client.bucket_exists(self.minio_bucket):
                    self.minio_client.make_bucket(self.minio_bucket)
            except Exception as e:
                logger.error(f"[MinIO Init Error]: {e}")

        consumer = None
        while self.running:
            try:
                if consumer is None:
                    consumer = self.consumer_factory()
                    logger.info("✓ [Kafka Consumer] Đã kết nối thành công tới Kafka")

                for message in consumer:
                    if not self.running:
                        break
                    alert_data = message.value
                    logger.info(
                        f"🚨 [KAFKA CONSUMED ALERT]: Device={alert_data.get('device_id')}, "
                        f"Score={alert_data.get('anomaly_score')}"
                    )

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
        """Giải quyết URL ảnh Snapshot (Claim-Check), lưu DB và broadcast ra WebSocket."""
        snapshot_key = alert.get("snapshot_key") or f"fall_{int(time.time() * 1000)}.jpg"
        snapshot_url = alert.get("snapshot_url") or f"/api/events/snapshots/{snapshot_key}"

        # Hỗ trợ tương thích ngược nếu payload cũ vẫn đính kèm image_base64
        if "image_base64" in alert:
            try:
                image_bytes = base64.b64decode(alert["image_base64"])
                if self.snapshot_saver:
                    snapshot_url = self.snapshot_saver(snapshot_key, image_bytes)
                del alert["image_base64"]
            except Exception as e:
                logger.error(f"[Snapshot Decode Error]: {e}")

        alert["snapshot_key"] = snapshot_key
        alert["snapshot_url"] = snapshot_url

        # 1. Lưu vào Database
        try:
            async with self.db_session_factory() as session:
                event_id = alert.get("event_id") or f"evt_{alert.get('device_id')}_{int(alert.get('timestamp', time.time()))}"
                existing = await session.execute(select(FallEvent).where(FallEvent.event_id == event_id))
                if not existing.scalar_one_or_none():
                    fall_event = FallEvent(
                        event_id=event_id,
                        device_id=alert.get("device_id", "edge-device-01"),
                        timestamp=float(alert.get("timestamp", time.time())),
                        anomaly_score=float(alert.get("anomaly_score", 0.0)),
                        threshold=float(alert.get("threshold", self.default_threshold)),
                        snapshot_url=snapshot_url,
                        snapshot_key=snapshot_key,
                        model_used=alert.get("model_used", "supervised_classifier"),
                        status="UNRESOLVED",
                    )
                    session.add(fall_event)
                    await session.commit()
                    logger.info(f"✓ [DB Saved]: Đã lưu sự cố {event_id} vào bảng fall_events.")
        except Exception as e:
            logger.error(f"[DB Save Error]: {e}")

        # 2. Đẩy Realtime tới Frontend qua WebSocket
        try:
            await self.ws_broadcaster.broadcast_alert(alert)
        except Exception as e:
            logger.error(f"[WS Broadcast Error]: {e}")
