"""
REST API endpoints for Level 2 & Bridge Coordinator:
DQN inference, Eclipse SUMO simulation control via TraCI API, and history logs.
"""

from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from api.schemas import (
    DecisionHistoryItem,
    PredictFromCVRequest,
    PredictFromCVResponse,
    SimulationRunSummary,
    SumoInjectRequest,
    SumoInjectResponse,
    SumoStartRequest,
    SumoStatusResponse,
    SumoStepResponse,
)
from api.services import bridge_service
from db.database import get_db
from db.models import DecisionLog, SimulationRun

router = APIRouter(prefix="/api/sumo", tags=["SUMO та ШІ-контролер DQN (Рівень 2)"])


@router.post("/start", response_model=SumoStatusResponse, summary="Запустити сесію симуляції SUMO")
def start_sumo_session(payload: Optional[SumoStartRequest] = None):
    req = payload or SumoStartRequest()
    try:
        return bridge_service.start(
            control_mode=req.control_mode,
            render_mode=req.render_mode,
            hybrid_cv=req.hybrid_cv,
            auto_step=req.auto_step,
            delta_time=req.delta_time,
            step_interval_sec=req.step_interval_sec,
            seed=req.seed,
            notes=req.notes,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Помилка запуску SUMO: {exc}") from exc


@router.post("/stop", response_model=SumoStatusResponse, summary="Зупинити сесію симуляції SUMO")
def stop_sumo_session():
    return bridge_service.stop()


@router.post("/step", response_model=SumoStepResponse, summary="Виконати один крок керування (Міст -> DQN -> SUMO)")
def execute_sumo_step(
    delta_time: Optional[int] = Query(default=None, ge=1, le=30, description="Тривалість кроку, с"),
):
    try:
        return bridge_service.step(delta_time=delta_time)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Помилка виконання кроку SUMO: {exc}") from exc


@router.post("/inject", response_model=SumoInjectResponse, summary="Динамічно додати транспорт (пікове навантаження)")
def inject_traffic(payload: SumoInjectRequest):
    try:
        return bridge_service.inject_vehicles(direction=payload.direction, count=payload.count)
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/status", response_model=SumoStatusResponse, summary="Поточний стан мосту та останній крок симуляції")
def get_sumo_status():
    return bridge_service.get_status()


@router.post(
    "/predict",
    response_model=PredictFromCVResponse,
    summary="Інференс DQN напряму за JSON-метриками з CV-мікросервісу",
)
def predict_phase_from_cv(payload: PredictFromCVRequest):
    try:
        lanes_dict = {lane_id: metric.model_dump() for lane_id, metric in payload.lanes.items()}
        return bridge_service.predict_from_metrics(
            lanes=lanes_dict,
            current_green_action=payload.current_green_action,
            use_cv_mapping=payload.use_cv_mapping,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Помилка інференсу DQN: {exc}") from exc


@router.get("/runs", response_model=List[SimulationRunSummary], summary="Перелік сесій симуляції з БД")
def list_simulation_runs(
    limit: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
):
    stmt = select(SimulationRun).order_by(desc(SimulationRun.id)).limit(limit)
    return list(db.scalars(stmt).all())


@router.get("/history", response_model=List[DecisionHistoryItem], summary="Історія рішень ШІ-агента з БД")
def get_decision_history(
    run_id: Optional[int] = Query(default=None, description="Фільтр за ідентифікатором сесії"),
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
):
    stmt = select(DecisionLog).order_by(desc(DecisionLog.id)).limit(limit)
    if run_id is not None:
        stmt = (
            select(DecisionLog)
            .where(DecisionLog.run_id == run_id)
            .order_by(desc(DecisionLog.id))
            .limit(limit)
        )
    return list(db.scalars(stmt).all())