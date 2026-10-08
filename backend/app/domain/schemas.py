from pydantic import BaseModel, ConfigDict
from typing import List, Optional

class FallEventBase(BaseModel):
    event_id: str
    device_id: str
    timestamp: float
    anomaly_score: float
    threshold: float
    snapshot_url: Optional[str] = None
    snapshot_key: Optional[str] = None
    model_used: Optional[str] = None
    acknowledged: bool = False
    status: str

class FallEventResponse(FallEventBase):
    id: str
    model_config = ConfigDict(from_attributes=True)

class PaginatedFallEvents(BaseModel):
    total: int
    limit: int
    offset: int
    events: List[FallEventResponse]

class FallEventStats(BaseModel):
    total_falls: int
    unresolved_falls: int
    active_devices: int

class AcknowledgeResponse(BaseModel):
    success: bool
    event: FallEventResponse
