from backend.app.core.logger import log
import asyncio
import json
import logging
import threading
import time
from kafka import KafkaConsumer
from sqlalchemy import select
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
        """Lưu DB và broadcast ra WebSocket."""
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
                        snapshot_url=alert.get("snapshot_url", ""),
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
