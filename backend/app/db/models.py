import uuid
from datetime import datetime, timezone
from sqlalchemy import Column, String, Float, Boolean, DateTime, Text
from app.db.session import Base

class FallEvent(Base):
    """
    Bảng lưu trữ các sự cố té ngã (Fall Anomaly Events)
    được đồng bộ từ Kafka alert worker vào Database.
    """
    __tablename__ = "fall_events"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    event_id = Column(String(100), unique=True, index=True, nullable=False)
    device_id = Column(String(50), index=True, nullable=False)
    timestamp = Column(Float, nullable=False) # Unix epoch time
    anomaly_score = Column(Float, nullable=False)
    threshold = Column(Float, nullable=False)
    snapshot_url = Column(String(500), nullable=False) # URL trỏ tới MinIO
    snapshot_key = Column(String(255), nullable=True)  # Object Key trong bucket MinIO
    model_used = Column(String(50), default="supervised_classifier")
    status = Column(String(20), default="UNRESOLVED")  # UNRESOLVED, CONFIRMED, FALSE_ALARM
    acknowledged = Column(Boolean, default=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc).replace(tzinfo=None))

    def to_dict(self):
        return {
            "id": self.id,
            "event_id": self.event_id,
            "device_id": self.device_id,
            "timestamp": self.timestamp,
            "anomaly_score": self.anomaly_score,
            "threshold": self.threshold,
            "snapshot_url": self.snapshot_url,
            "snapshot_key": self.snapshot_key,
            "model_used": self.model_used,
            "status": self.status,
            "acknowledged": self.acknowledged,
            "created_at": self.created_at.isoformat() if self.created_at else None
        }
