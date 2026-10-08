import json
from minio import Minio
from kafka import KafkaConsumer
from backend.app.core.config import settings
from backend.app.infrastructure.ws_hub import ws_hub
from backend.app.db.session import AsyncSessionLocal
from .kafka_consumer import KafkaAlertConsumerWorker

# Instantiate Minio Client
minio_client = None
try:
    minio_client = Minio(
        settings.MINIO_ENDPOINT,
        access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY,
        secure=False
    )
except Exception as e:
    import logging
    logging.getLogger(__name__).error(f"Failed to initialize Minio in DI container: {e}")

# Consumer factory
def create_kafka_consumer() -> KafkaConsumer:
    return KafkaConsumer(
        settings.KAFKA_TOPIC_ALERTS,
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
        group_id=settings.KAFKA_GROUP_ID,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        consumer_timeout_ms=1000
    )

# Instantiate the Kafka Worker
kafka_worker = KafkaAlertConsumerWorker(
    minio_client=minio_client,
    minio_bucket=settings.MINIO_BUCKET,
    consumer_factory=create_kafka_consumer,
    db_session_factory=AsyncSessionLocal,
    ws_broadcaster=ws_hub,
    default_threshold=settings.ANOMALY_THRESHOLD
)
