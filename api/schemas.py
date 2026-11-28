"""
Pydantic v2 schemas for request validation and API responses.
"""

from datetime import datetime
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


# ======================================================================
# Computer Vision (Level 1) Schemas
# ======================================================================

class LaneMetricSchema(BaseModel):
    queue_count: int = Field(..., ge=0, description="Кількість зупинених авто в черзі (N)")
    queue_length: float = Field(..., ge=0.0, description="Просторова довжина черги, м (L)")
    density: float = Field(..., ge=0.0, le=1.0, description="Нормалізована щільність смуги (D)")


class CVStartRequest(BaseModel):
    video_path: Optional[str] = Field(
        default=None,
        description="Шлях до відеофайлу або RTSP-потоку (за замовчуванням TEST_VIDEO_PATH)",
    )
    loop: bool = Field(
        default=True,
        description="Зациклювати відеопотік після завершення для безперервної демонстрації",
    )
    queue_speed_threshold_kmh: float = Field(
        default=5.0,
        ge=0.5,
        le=120.0,
        description="Поріг швидкості для класифікації черги, км/год",
    )


class CVMetricsResponse(BaseModel):
    running: bool
    source: str
    frame_index: int
    fps: float
    updated_at: Optional[datetime] = None
    total_queue_vehicles: int
    total_queue_length_m: float
    lanes: Dict[str, LaneMetricSchema]


class CVMetricHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    timestamp: datetime
    source: str
    frame_index: int
    lane_id: str
    queue_count: int
    queue_length_m: float
    density: float


# ======================================================================
# RL Agent & SUMO Simulation (Level 2 / Bridge) Schemas
# ======================================================================

class QValuesSchema(BaseModel):
    NS: float
    EW: float


class AgentDecisionSchema(BaseModel):
    action: int
    direction: str
    phase_name: str
    sumo_phase: int
    will_switch: bool
    decision_text: str
    q_values: QValuesSchema
    confidence_margin: float


class PredictFromCVRequest(BaseModel):
    lanes: Dict[str, LaneMetricSchema] = Field(
        ...,
        description="Словник метрик по смугах (формат CV або SUMO)",
    )
    current_green_action: Literal[0, 1] = Field(
        default=0,
        description="Поточна активна зелена фаза: 0 — Північ–Південь, 1 — Схід–Захід",
    )
    use_cv_mapping: bool = Field(
        default=True,
        description="Застосовувати мапінг lane_1..lane_6 -> смуги SUMO",
    )


class PredictFromCVResponse(BaseModel):
    state_vector: List[float]
    decision: AgentDecisionSchema


class SumoStartRequest(BaseModel):
    control_mode: Literal["dqn", "static"] = Field(
        default="dqn",
        description="Режим керування: 'dqn' (ШІ-агент) або 'static' (статичний таймер)",
    )
    render_mode: Literal["none", "human"] = Field(
        default="none",
        description="Режим візуалізації SUMO: 'none' (безголовий) або 'human' (SUMO-GUI)",
    )
    hybrid_cv: bool = Field(
        default=False,
        description="Гібридний режим: доповнювати вектор стану даними з CV-мікросервісу",
    )
    auto_step: bool = Field(
        default=False,
        description="Автоматично виконувати кроки симуляції у фоновому потоці",
    )
    delta_time: int = Field(
        default=5,
        ge=1,
        le=30,
        description="Тривалість кроку керування (с)",
    )
    step_interval_sec: float = Field(
        default=0.5,
        ge=0.05,
        le=10.0,
        description="Пауза між кроками у фоновому режимі (с)",
    )
    seed: Optional[int] = Field(default=42, description="Зерно генератора випадкових чисел SUMO")
    notes: Optional[str] = Field(default=None, max_length=255)


class SumoInjectRequest(BaseModel):
    direction: Literal["north", "south", "east", "west"] = Field(
        ...,
        description="Напрямок під'їзду для генерації додаткового трафіку",
    )
    count: int = Field(default=3, ge=1, le=20, description="Кількість автомобілів")


class SumoInjectResponse(BaseModel):
    direction: str
    injected_count: int
    vehicle_ids: List[str]


class SumoStepResponse(BaseModel):
    run_id: int
    sim_time: float
    control_mode: str
    hybrid_cv_enabled: bool
    active_direction: str
    sumo_phase: int
    phase_switched: bool
    step_seconds: int
    queue_vehicles: float
    queue_length_m: float
    max_queue_length_m: float
    mean_waiting_time_s: float
    waiting_pedestrians: float
    new_stops: int
    throughput: int
    reward: float
    is_finished: bool
    decision: Optional[AgentDecisionSchema] = None
    lanes: Dict[str, LaneMetricSchema]
    state_vector: List[float]


class SumoStatusResponse(BaseModel):
    connected: bool
    auto_running: bool
    run_id: Optional[int] = None
    control_mode: str
    render_mode: str
    hybrid_cv_enabled: bool
    sim_time: float
    latest_step: Optional[SumoStepResponse] = None


class DecisionHistoryItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    run_id: int
    timestamp: datetime
    sim_time_s: float
    control_mode: str
    active_direction: str
    action: int
    phase_switched: bool
    q_value_ns: Optional[float] = None
    q_value_ew: Optional[float] = None
    queue_vehicles: float
    queue_length_m: float
    max_queue_length_m: float
    mean_waiting_time_s: float
    waiting_pedestrians: float
    new_stops: int
    throughput: int
    reward: float


class SimulationRunSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    started_at: datetime
    ended_at: Optional[datetime] = None
    control_mode: str
    hybrid_cv_enabled: bool
    notes: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    cv_running: bool
    sumo_connected: bool
    agent_loaded: bool
    database_ready: bool