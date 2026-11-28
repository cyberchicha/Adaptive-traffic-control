"""
REST API endpoints for Level 1: Computer Vision monitoring microservice
(YOLOv8n + SORT + IPM Homography).
"""

import asyncio
from typing import List, Optional

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from api.schemas import (
    CVMetricHistoryItem,
    CVMetricsResponse,
    CVStartRequest,
)
from api.services import cv_service
from db.database import get_db
from db.models import CVMetricRecord

router = APIRouter(prefix="/api/cv", tags=["Computer Vision (Рівень 1)"])


def _make_placeholder_jpeg(message: str = "CV Stream Offline") -> bytes:
    """
    Generates a lightweight placeholder JPEG frame when the CV stream is stopped
    or initializing, preventing broken image icons in the web dashboard.
    """
    canvas = np.zeros((360, 640, 3), dtype=np.uint8)
    canvas[:] = (24, 28, 36)
    cv2.putText(
        canvas,
        message,
        (135, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (180, 210, 240),
        2,
    )
    _, encoded = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    return encoded.tobytes()


@router.post("/start", response_model=CVMetricsResponse, summary="Запустити відеоаналітику CV")
def start_cv_stream(payload: Optional[CVStartRequest] = None):
    req = payload or CVStartRequest()
    try:
        return cv_service.start(
            video_path=req.video_path,
            loop=req.loop,
            queue_speed_threshold_kmh=req.queue_speed_threshold_kmh,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Помилка запуску CV-потоку: {exc}") from exc


@router.post("/stop", response_model=CVMetricsResponse, summary="Зупинити відеоаналітику CV")
def stop_cv_stream():
    cv_service.stop()
    return cv_service.get_latest_metrics()


@router.get("/metrics", response_model=CVMetricsResponse, summary="Отримати поточні метрики N, L, D")
def get_cv_metrics():
    return cv_service.get_latest_metrics()


@router.get("/video_feed", summary="Потокове відео MJPEG із розміткою YOLOv8/SORT")
async def get_video_feed():
    async def frame_generator():
        placeholder = _make_placeholder_jpeg("CV Stream Offline / Waiting...")
        while True:
            frame_bytes = cv_service.get_latest_jpeg()
            if frame_bytes is None:
                frame_bytes = placeholder

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
            )
            await asyncio.sleep(0.05)

    return StreamingResponse(
        frame_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/history", response_model=List[CVMetricHistoryItem], summary="Історія телеметрії CV з БД")
def get_cv_history(
    lane_id: Optional[str] = Query(default=None, description="Фільтр за ідентифікатором смуги"),
    limit: int = Query(default=60, ge=1, le=500, description="Максимальна кількість записів"),
    db: Session = Depends(get_db),
):
    stmt = select(CVMetricRecord).order_by(desc(CVMetricRecord.id)).limit(limit)
    if lane_id:
        stmt = (
            select(CVMetricRecord)
            .where(CVMetricRecord.lane_id == lane_id)
            .order_by(desc(CVMetricRecord.id))
            .limit(limit)
        )

    return list(db.scalars(stmt).all())