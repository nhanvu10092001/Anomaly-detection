import json
import asyncio
import threading
from kafka import KafkaConsumer

from backend.app.core.config import settings

KAFKA_BOOTSTRAP_SERVERS = settings.KAFKA_BOOTSTRAP_SERVERS
KAFKA_TOPIC_ALERTS = settings.KAFKA_TOPIC_ALERTS

class KafkaAlertConsumer:
    """Consumer chạy ngầm trên Central Backend lắng nghe các cảnh báo té ngã từ Edge Devices."""
    def __init__(self):
        self.running = False
        self.alerts_history = []
        self.consumer = None
        self.thread = None

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run_consumer, daemon=True)
        self.thread.start()

    def _run_consumer(self):
        # Đợi Kafka Broker khởi động
        for _ in range(15):
            if not self.running:
                return
            try:
                self.consumer = KafkaConsumer(
                    KAFKA_TOPIC_ALERTS,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(","),
                    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                    auto_offset_reset="latest",
                    group_id="backend-alert-monitor",
                    consumer_timeout_ms=1000
                )
                print(f"-> [Backend Kafka Consumer] Đã kết nối và lắng nghe topic '{KAFKA_TOPIC_ALERTS}'")
                break
            except Exception:
                import time
                time.sleep(2)

        if not self.consumer:
            print("-> [Backend Kafka Consumer Warning]: Không thể kết nối Kafka Broker, chuyển sang chế độ Standby.")
            return

        while self.running:
            try:
                for message in self.consumer:
                    if not self.running:
                        break
                    alert_data = message.value
                    print(f"🚨 [BACKEND KAFKA ALERT RECEIVED]: {alert_data.get('event')} từ {alert_data.get('device_id')}")
                    self.alerts_history.append(alert_data)
                    if len(self.alerts_history) > 100:
                        self.alerts_history.pop(0)
            except Exception:
                import time
                time.sleep(1)

    def stop(self):
        self.running = False
        if self.consumer:
            self.consumer.close()

kafka_consumer = KafkaAlertConsumer()
