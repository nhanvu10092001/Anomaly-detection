import json
import time
from minio import Minio
from kafka import KafkaProducer
from edge.config import settings
from edge.engine import pipeline
from edge.edge_agent import EdgeAgent, EdgeVideoRelayClient
from edge.audio_alarm import EdgeAudioAlarm

def setup_minio() -> Minio | None:
    for attempt in range(1, 10):
        try:
            client = Minio(
                settings.MINIO_ENDPOINT,
                access_key=settings.MINIO_ACCESS_KEY,
                secret_key=settings.MINIO_SECRET_KEY,
                secure=False
            )
            if not client.bucket_exists(settings.MINIO_BUCKET):
                client.make_bucket(settings.MINIO_BUCKET)
                # Đặt policy cho phép đọc công khai ảnh snapshot trong bucket
                policy = {
                    "Version": "2012-10-17",
                    "Statement": [
                        {
                            "Effect": "Allow",
                            "Principal": {"AWS": ["*"]},
                            "Action": ["s3:GetObject"],
                            "Resource": [f"arn:aws:s3:::{settings.MINIO_BUCKET}/*"]
                        }
                    ]
                }
                client.set_bucket_policy(settings.MINIO_BUCKET, json.dumps(policy))
            print(f"✓ [Edge MinIO] Kết nối MinIO thành công tại {settings.MINIO_ENDPOINT}, bucket: '{settings.MINIO_BUCKET}'")
            return client
        except Exception as e:
            print(f"-> [Edge MinIO] Đang đợi MinIO sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
    return None

def setup_kafka_producer() -> KafkaProducer | None:
    for attempt in range(1, 10):
        try:
            producer = KafkaProducer(
                bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
                value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                acks=1,
                retries=3,
                request_timeout_ms=10000
            )
            print(f"✓ [Edge Kafka] Đã kết nối thành công tới Kafka Broker tại {settings.KAFKA_BOOTSTRAP_SERVERS}")
            return producer
        except Exception as e:
            print(f"-> [Edge Kafka] Đang đợi Kafka sẵn sàng (lần thử {attempt}/10): {e}")
            time.sleep(2)
    return None

producer = setup_kafka_producer()
minio_client = setup_minio()
video_relay = EdgeVideoRelayClient(
    ws_url=settings.BACKEND_WS_URL,
    frame_interval_sec=settings.FRAME_INTERVAL_SEC,
    reconnect_delay_sec=settings.RECONNECT_DELAY_SEC
)
audio_alarm = EdgeAudioAlarm()

edge_agent = EdgeAgent(
    device_id=settings.DEVICE_ID,
    pipeline=pipeline,
    kafka_producer=producer,
    minio_client=minio_client,
    video_relay=video_relay,
    audio_alarm=audio_alarm,
    kafka_topic_telemetry=settings.KAFKA_TOPIC_TELEMETRY,
    kafka_topic_alerts=settings.KAFKA_TOPIC_ALERTS,
    kafka_topic_commands=settings.KAFKA_TOPIC_COMMANDS,
    kafka_bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
    minio_bucket=settings.MINIO_BUCKET,
    minio_public_url=settings.MINIO_PUBLIC_URL,
    alert_cooldown_sec=settings.ALERT_COOLDOWN_SEC,
    frame_interval_sec=settings.FRAME_INTERVAL_SEC,
    simulate_fall_trigger_file=settings.SIMULATE_FALL_TRIGGER_FILE,
    simulate_fall_duration_sec=settings.SIMULATE_FALL_DURATION_SEC
)
