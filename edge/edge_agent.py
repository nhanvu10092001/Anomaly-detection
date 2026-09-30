import os
import time
import json
import io
from kafka import KafkaProducer
from minio import Minio
from backend.app.engine.pipeline import pipeline

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "message-queue:9092")
DEVICE_ID = os.getenv("DEVICE_ID", "edge-device-01")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "file-storage:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = "fall-snapshots"

KAFKA_TOPIC_TELEMETRY = "aiot.telemetry"
KAFKA_TOPIC_ALERTS = "aiot.alerts"

def setup_minio() -> Minio | None:
    try:
        client = Minio(
            MINIO_ENDPOINT,
            access_key=MINIO_ACCESS_KEY,
            secret_key=MINIO_SECRET_KEY,
            secure=False
        )
        if not client.bucket_exists(MINIO_BUCKET):
            client.make_bucket(MINIO_BUCKET)
        print(f"-> [Edge MinIO] Kết nối Storage thành công, bucket: {MINIO_BUCKET}")
        return client
    except Exception as e:
        print(f"-> [Edge MinIO Warning]: Không thể kết nối MinIO ({e}), tạm thời bỏ qua lưu trữ ảnh.")
        return None

def setup_kafka_producer() -> KafkaProducer | None:
    for attempt in range(1, 10):
        try:
            producer = KafkaProducer(
                bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(","),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks=1,
                retries=3,
                request_timeout_ms=10000
            )
            print(f"-> [Edge Kafka] Đã kết nối thành công tới Kafka Broker tại {KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except Exception as e:
            print(f"-> [Edge Kafka] Đang đợi Kafka Broker sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
    return None

def main():
    print(f"==================================================")
    print(f"  KHỞI ĐỘNG EDGE AI AGENT (KAFKA STREAM): {DEVICE_ID} ")
    print(f"==================================================")

    producer = setup_kafka_producer()
    minio_client = setup_minio()

    last_alert_time = 0.0
    alert_cooldown = 3.0

    print("-> Bắt đầu vòng lặp suy luận AIoT và phát luồng Kafka...")
    try:
        while True:
            jpeg_bytes, telemetry = pipeline.process_frame()
            telemetry["device_id"] = DEVICE_ID

            # 1. Gửi Telemetry Message qua Kafka
            if producer:
                try:
                    producer.send(KAFKA_TOPIC_TELEMETRY, value=telemetry)
                except Exception as e:
                    print(f"[Kafka Send Telemetry Error]: {e}")

            # 2. Xử lý khi phát hiện té ngã
            if telemetry["status"] == "FALL_DETECTED":
                now = time.time()
                if now - last_alert_time > alert_cooldown:
                    last_alert_time = now
                    snapshot_name = f"fall_{DEVICE_ID}_{int(now)}.jpg"
                    snapshot_url = f"http://{MINIO_ENDPOINT}/{MINIO_BUCKET}/{snapshot_name}"

                    # Lưu snapshot lên MinIO
                    if minio_client:
                        try:
                            minio_client.put_object(
                                MINIO_BUCKET,
                                snapshot_name,
                                io.BytesIO(jpeg_bytes),
                                len(jpeg_bytes),
                                content_type="image/jpeg"
                            )
                            print(f"[EDGE ALARM]: Đã lưu snapshot lên MinIO: {snapshot_name}")
                        except Exception as e:
                            print(f"[MinIO Upload Error]: {e}")

                    # Gửi cảnh báo khẩn cấp vào Kafka Alerts Topic
                    alert_payload = {
                        "event": "FALL_DETECTED",
                        "device_id": DEVICE_ID,
                        "timestamp": now,
                        "anomaly_score": telemetry["anomaly_score"],
                        "threshold": telemetry["threshold"],
                        "snapshot_url": snapshot_url,
                        "model": telemetry["active_model_name"]
                    }
                    if producer:
                        try:
                            future = producer.send(KAFKA_TOPIC_ALERTS, value=alert_payload)
                            future.get(timeout=2)
                            print(f"🚨 [KAFKA EVENT PRODUCED]: Đã bắn cảnh báo té ngã tới topic '{KAFKA_TOPIC_ALERTS}'")
                        except Exception as e:
                            print(f"[Kafka Send Alert Error]: {e}")

            time.sleep(0.035)
    except KeyboardInterrupt:
        print("-> Đang dừng Edge Agent...")
    finally:
        if producer:
            producer.flush()
            producer.close()

if __name__ == "__main__":
    main()
