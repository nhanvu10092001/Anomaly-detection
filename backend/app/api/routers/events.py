from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc, func
from backend.app.db.session import get_db
from backend.app.db.models import FallEvent
from backend.app.domain.schemas import PaginatedFallEvents, FallEventStats, AcknowledgeResponse

router = APIRouter(prefix="/api/events", tags=["Fall Events"])

@router.get("", response_model=PaginatedFallEvents)
async def get_fall_events(
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    device_id: str | None = Query(None),
    db: AsyncSession = Depends(get_db)
):
    """Lấy danh sách các sự cố té ngã đã được ghi nhận trong cơ sở dữ liệu."""
    query = select(FallEvent).order_by(desc(FallEvent.timestamp))
    if device_id:
        query = query.where(FallEvent.device_id == device_id)

    total_query = select(func.count(FallEvent.id))
    if device_id:
        total_query = total_query.where(FallEvent.device_id == device_id)

    total_res = await db.execute(total_query)
    total = total_res.scalar() or 0

    res = await db.execute(query.offset(offset).limit(limit))
    events = res.scalars().all()

    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "events": events
    }

@router.get("/stats", response_model=FallEventStats)
async def get_event_stats(db: AsyncSession = Depends(get_db)):
    """Thống kê tổng số vụ ngã, số vụ chưa giải quyết."""
    total_res = await db.execute(select(func.count(FallEvent.id)))
    unresolved_res = await db.execute(select(func.count(FallEvent.id)).where(FallEvent.acknowledged == False))
    devices_res = await db.execute(select(func.count(func.distinct(FallEvent.device_id))))

    return {
        "total_falls": total_res.scalar() or 0,
        "unresolved_falls": unresolved_res.scalar() or 0,
        "active_devices": devices_res.scalar() or 0
    }

@router.post("/{event_id}/acknowledge", response_model=AcknowledgeResponse)
async def acknowledge_event(event_id: str, db: AsyncSession = Depends(get_db)):
    """Xác nhận đã xử lý sự cố té ngã."""
    query = select(FallEvent).where(FallEvent.event_id == event_id)
    res = await db.execute(query)
    event = res.scalar_one_or_none()

    if not event:
        # Thử tìm theo primary key id
        try:
            query_id = select(FallEvent).where(FallEvent.id == int(event_id))
            res_id = await db.execute(query_id)
            event = res_id.scalar_one_or_none()
        except ValueError:
            pass

    if not event:
        raise HTTPException(status_code=404, detail="Không tìm thấy sự kiện")

    event.acknowledged = True
    event.status = "RESOLVED"
    await db.commit()
    await db.refresh(event)

    return {
        "success": True,
        "event": event
    }
