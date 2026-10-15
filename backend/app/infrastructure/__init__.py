import collections
import io
import json
import logging
import threading
import urllib3
from minio import Minio
from kafka import KafkaConsumer, KafkaProducer
from app.core.config import settings
from app.infrastructure.ws_hub import ws_hub
from app.db.session import AsyncSessionLocal
from .kafka_consumer import KafkaAlertConsumerWorker

logger = logging.getLogger(__name__)

minio_client = None
try:
    minio_client = Minio(
        settings.MINIO_ENDPOINT,
        access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY,
        secure=False,
        http_client=urllib3.PoolManager(
            timeout=urllib3.Timeout(connect=0.5, read=2.0),
            retries=urllib3.Retry(total=0, connect=0, read=0, redirect=0),
        ),
    )
except Exception as e:
    logger.error(f"Failed to initialize Minio: {e}")

_SNAPSHOT_CACHE: collections.OrderedDict[str, bytes] = collections.OrderedDict()
_SNAPSHOT_CACHE_MAX = 64
_MINIO_BUCKET_READY = False


def save_snapshot_bytes(snapshot_key: str, image_bytes: bytes) -> str:
    """Lưu ảnh Snapshot vào MinIO bucket (kèm bộ đệm LRU phục vụ truy xuất nhanh/local dev)."""
    global _MINIO_BUCKET_READY
    if snapshot_key in _SNAPSHOT_CACHE:
        _SNAPSHOT_CACHE.move_to_end(snapshot_key)
    _SNAPSHOT_CACHE[snapshot_key] = image_bytes
    while len(_SNAPSHOT_CACHE) > _SNAPSHOT_CACHE_MAX:
        _SNAPSHOT_CACHE.popitem(last=False)

    if minio_client:
        try:
            if not _MINIO_BUCKET_READY:
                if not minio_client.bucket_exists(settings.MINIO_BUCKET):
                    minio_client.make_bucket(settings.MINIO_BUCKET)
                _MINIO_BUCKET_READY = True
            minio_client.put_object(
                bucket_name=settings.MINIO_BUCKET,
                object_name=snapshot_key,
                data=io.BytesIO(image_bytes),
                length=len(image_bytes),
                content_type="image/jpeg",
            )
        except Exception as e:
            logger.warning(f"[MinIO Put Warning]: {e}")

    return f"/api/events/snapshots/{snapshot_key}"


def load_snapshot_bytes(snapshot_key: str) -> bytes | None:
    """Đọc ảnh Snapshot từ bộ đệm LRU hoặc trực tiếp từ MinIO Object Storage."""
    if snapshot_key in _SNAPSHOT_CACHE:
        return _SNAPSHOT_CACHE[snapshot_key]

    if minio_client:
        try:
            resp = minio_client.get_object(settings.MINIO_BUCKET, snapshot_key)
            try:
                data = resp.read()
                _SNAPSHOT_CACHE[snapshot_key] = data
                while len(_SNAPSHOT_CACHE) > _SNAPSHOT_CACHE_MAX:
                    _SNAPSHOT_CACHE.popitem(last=False)
                return data
            finally:
                resp.close()
                resp.release_conn()
        except Exception as e:
            logger.warning(f"[MinIO Get Warning]: {e}")

    return None


class KafkaCommandProducer:
    """Singleton KafkaProducer tái sử dụng kết nối TCP cho các lệnh điều khiển xuống Edge."""

    def __init__(self, bootstrap_servers: str, topic: str):
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._producer: KafkaProducer | None = None
        self._lock = threading.Lock()

    def _get_or_create(self) -> KafkaProducer | None:
        if self._producer is not None:
            return self._producer
        with self._lock:
            if self._producer is None:
                try:
                    self._producer = KafkaProducer(
                        bootstrap_servers=self.bootstrap_servers.split(","),
                        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
                        acks=1,
                        retries=2,
                        request_timeout_ms=3000,
                    )
                except Exception as e:
                    logger.warning(f"[KafkaCommandProducer] Không thể kết nối Kafka: {e}")
                    self._producer = None
            return self._producer

    def publish(self, payload: dict):
        producer = self._get_or_create()
        if not producer:
            return
        try:
            producer.send(self.topic, payload)
        except Exception as e:
            logger.warning(f"[KafkaCommandProducer] Lỗi gửi lệnh: {e}")
            with self._lock:
                try:
                    if self._producer:
                        self._producer.close(timeout=1)
                except Exception:
                    pass
                self._producer = None

    def close(self):
        with self._lock:
            if self._producer is not None:
                try:
                    self._producer.flush(timeout=1)
                    self._producer.close(timeout=1)
                except Exception:
                    pass
                self._producer = None


kafka_command_producer = KafkaCommandProducer(
    bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS,
    topic=settings.KAFKA_TOPIC_COMMANDS,
)


def create_kafka_consumer() -> KafkaConsumer:
    return KafkaConsumer(
        settings.KAFKA_TOPIC_ALERTS,
        bootstrap_servers=settings.KAFKA_BOOTSTRAP_SERVERS.split(","),
        group_id=settings.KAFKA_GROUP_ID,
        auto_offset_reset="latest",
        enable_auto_commit=True,
        value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        consumer_timeout_ms=1000,
    )


kafka_worker = KafkaAlertConsumerWorker(
    minio_client=minio_client,
    minio_bucket=settings.MINIO_BUCKET,
    consumer_factory=create_kafka_consumer,
    db_session_factory=AsyncSessionLocal,
    ws_broadcaster=ws_hub,
    default_threshold=settings.DEFAULT_THRESHOLD,
    snapshot_saver=save_snapshot_bytes,
)
