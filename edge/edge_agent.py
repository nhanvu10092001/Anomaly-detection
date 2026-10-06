import os
import time
import json
import io
import uuid
import threading
from kafka import KafkaProducer
from minio import Minio
from websockets.sync.client import connect as ws_connect
from backend.app.engine.pipeline import pipeline
from edge.audio_alarm import EdgeAudioAlarm

DEVICE_ID = os.getenv("DEVICE_ID", "edge-device-01")
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "message-queue:9092")
KAFKA_TOPIC_TELEMETRY = os.getenv("KAFKA_TOPIC_TELEMETRY", "aiot.telemetry")
KAFKA_TOPIC_ALERTS = os.getenv("KAFKA_TOPIC_ALERTS", "aiot.alerts")

MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "file-storage:9000")
MINIO_ACCESS_KEY = os.getenv("MINIO_ACCESS_KEY", "minioadmin")
MINIO_SECRET_KEY = os.getenv("MINIO_SECRET_KEY", "minioadmin")
MINIO_BUCKET = os.getenv("MINIO_BUCKET", "fall-snapshots")
MINIO_PUBLIC_URL = os.getenv("MINIO_PUBLIC_URL", "http://localhost:9000")

BACKEND_WS_URL = os.getenv("BACKEND_WS_URL", f"ws://backend:8000/ws/edge-feed/{DEVICE_ID}")

def setup_minio() -> Minio | None:
    for attempt in range(1, 10):
        try:
            client = Minio(
                MINIO_ENDPOINT,
                access_key=MINIO_ACCESS_KEY,
                secret_key=MINIO_SECRET_KEY,
                secure=False
            )
            if not client.bucket_exists(MINIO_BUCKET):
                client.make_bucket(MINIO_BUCKET)
                # Đặt policy cho phép đọc công khai ảnh snapshot trong bucket
                policy = {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"AWS": ["*"]},
                            "Action": ["s3:GetObject"],
                            "Resource": [f"arn:aws:s3:::{MINIO_BUCKET}/*"]
                        }
                    ]
                }
                client.set_bucket_policy(MINIO_BUCKET, json.dumps(policy))
            print(f"✓ [Edge MinIO] Kết nối MinIO thành công tại {MINIO_ENDPOINT}, bucket: '{MINIO_BUCKET}'")
            return client
        except Exception as e:
            print(f"-> [Edge MinIO] Đang đợi MinIO sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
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
            print(f"✓ [Edge Kafka] Đã kết nối thành công tới Kafka Broker tại {KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except Exception as e:
            print(f"-> [Edge Kafka] Đang đợi Kafka sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
    return None

KAFKA_TOPIC_COMMANDS = os.getenv("KAFKA_TOPIC_COMMANDS", "aiot.commands")

def start_command_listener(pipeline):
    """Luồng lắng nghe lệnh điều khiển từ Backend qua Kafka (không ảnh hưởng tới WebSocket video)."""
    def _worker():
        from kafka import KafkaConsumer
        for _ in range(10):
            try:
                consumer = KafkaConsumer(
                    KAFKA_TOPIC_COMMANDS,
                    bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS.split(","),
                    value_deserializer=lambda m: json.loads(m.decode("utf-8")),
                    group_id=f"edge-cmd-{DEVICE_ID}-{int(time.time())}",
                    auto_offset_reset="latest"
                )
                print(f"✓ [Edge Command Listener] Đang lắng nghe lệnh tại topic '{KAFKA_TOPIC_COMMANDS}'")
                for msg in consumer:
                    val = msg.value
                    if val.get("command") == "TRIGGER_FALL":
                        dur = float(val.get("duration_sec", 3.0))
                        pipeline.trigger_fall_simulation(dur)
                        print(f"⚡ [Edge Command Listener] Nhận lệnh TRIGGER_FALL {dur}s!")
                break
            except Exception as e:
                time.sleep(2)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()

class EdgeVideoRelayClient:
    """Luồng WebSocket client đẩy trực tiếp frame camera JPEG lên Backend server."""
    def __init__(self, ws_url: str):
        self.ws_url = ws_url
        self.connected = False
        self.latest_frame: bytes | None = None
        self.latest_telemetry: dict | None = None
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def send_frame(self, frame_bytes: bytes, telemetry: dict | None = None):
        with self.lock:
            self.latest_frame = frame_bytes
            if telemetry is not None:
                self.latest_telemetry = telemetry

    def _run_loop(self):
        while self.running:
            try:
                with ws_connect(self.ws_url, open_timeout=5) as ws:
                    self.connected = True
                    print(f"✓ [Edge Streamer] Đã kết nối WebSocket tới Backend tại {self.ws_url}")

                    while self.running and self.connected:
                        frame = None
                        tel = None
                        with self.lock:
                            frame = self.latest_frame
                            tel = self.latest_telemetry
                        if frame:
                            try:
                                ws.send(frame)
                                if tel:
                                    ws.send(json.dumps(tel))
                            except Exception:
                                self.connected = False
                                break
                        time.sleep(0.1) # 10 FPS
            except Exception:
                self.connected = False
                time.sleep(3) # Thử kết nối lại sau 3s

    def close(self):
        self.running = False

def main():
    print("==================================================")
    print(f"  KHỞI ĐỘNG EDGE AI AGENT: {DEVICE_ID} ")
    print(f"  Kafka: {KAFKA_BOOTSTRAP_SERVERS}")
    print(f"  MinIO: {MINIO_ENDPOINT}")
    print(f"  Relay: {BACKEND_WS_URL}")
    print("==================================================")

    producer = setup_kafka_producer()
    minio_client = setup_minio()
    video_relay = EdgeVideoRelayClient(BACKEND_WS_URL)
    audio_alarm = EdgeAudioAlarm(cooldown=3.0)
    start_command_listener(pipeline)

    last_alert_time = 0.0
    alert_cooldown = 3.0 # Không spam alert trong vòng 3s

    print("-> Bắt đầu vòng lặp suy luận AIoT tại thiết bị biên...")
    try:
        while True:
            # Kiểm tra file kích hoạt giả lập kiểm thử
            if os.path.exists("/tmp/simulate_fall"):
                try:
                    os.remove("/tmp/simulate_fall")
                except Exception:
                    pass
                pipeline.trigger_fall_simulation(3.0)
                print("⚡ [Edge] Kích hoạt giả lập ngã qua file trigger!")

            # Suy luận Stage 1 (YOLO-Pose) + Stage 2 (Student Anomaly INT8)
            jpeg_bytes, telemetry = pipeline.process_frame()
            telemetry["device_id"] = DEVICE_ID

            # 1. Stream frame camera sang Backend qua WebSocket
            video_relay.send_frame(jpeg_bytes, telemetry)

            # 2. Gửi định kỳ Telemetry sang Kafka Topic
            if producer:
                try:
                    producer.send(KAFKA_TOPIC_TELEMETRY, value=telemetry)
                except Exception as e:
                    print(f"[Kafka Send Telemetry Error]: {e}")

            # 3. XỬ LÝ ANOMALY (PHÁT HIỆN TÉ NGÃ)
            if telemetry["status"] == "FALL_DETECTED":
                now = time.time()
                if now - last_alert_time > alert_cooldown:
                    last_alert_time = now
                    event_id = f"evt_{DEVICE_ID}_{int(now * 1000)}"
                    score = float(telemetry.get("anomaly_score", 0.0))

                    # Bước 3.0: PHÁT CẢNH BÁO ÂM THANH TRỰC TIẾP TRÊN THIẾT BỊ BIÊN (EDGE ALARM / BUZZER)
                    audio_alarm.trigger(event_id=event_id, score=score)

                    snapshot_name = f"fall_{DEVICE_ID}_{int(now)}.jpg"
                    snapshot_url = f"{MINIO_PUBLIC_URL}/{MINIO_BUCKET}/{snapshot_name}"

                    # Bước 3.1: Đẩy ảnh Snapshot trực tiếp từ Edge lên MinIO
                    if minio_client:
                        try:
                            minio_client.put_object(
                                bucket_name=MINIO_BUCKET,
                                object_name=snapshot_name,
                                data=io.BytesIO(jpeg_bytes),
                                length=len(jpeg_bytes),
                                content_type="image/jpeg"
                            )
                            print(f"📸 [MinIO Snapshot Uploaded]: {snapshot_name} ({len(jpeg_bytes)/1024:.1f} KB)")
                        except Exception as e:
                            print(f"[MinIO Upload Error]: {e}")

                    # Bước 3.2: Bắn Event vào Kafka Topic aiot.alerts
                    alert_payload = {
                        "event_id": event_id,
                        "device_id": DEVICE_ID,
                        "timestamp": now,
                        "event_type": "FALL_DETECTED",
                        "anomaly_score": float(telemetry["anomaly_score"]),
                        "threshold": float(telemetry["threshold"]),
                        "snapshot_url": snapshot_url,
                        "snapshot_key": snapshot_name,
                        "model_used": telemetry.get("active_model_name", "student_int8")
                    }

                    if producer:
                        try:
                            future = producer.send(KAFKA_TOPIC_ALERTS, value=alert_payload)
                            future.get(timeout=2)
                            print(f"🚨 [KAFKA EVENT PRODUCED]: Đã bắn cảnh báo ngã '{event_id}' vào topic '{KAFKA_TOPIC_ALERTS}'")
                        except Exception as e:
                            print(f"[Kafka Send Alert Error]: {e}")

            time.sleep(0.1) # 10 FPS
    except KeyboardInterrupt:
        print("-> Đang dừng Edge Agent...")
    finally:
        video_relay.close()
        if producer:
            producer.flush()
            producer.close()

if __name__ == "__main__":
    main()
