"""
ORM models for persisting CV telemetry, simulation runs, and RL agent decisions.
"""

from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from db.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class SimulationRun(Base):
    """
    Metadata and lifecycle record for a single traffic control session
    (DQN, static baseline, or hybrid CV-to-SUMO bridge).
    """

    __tablename__ = "simulation_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    control_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="dqn")
    hybrid_cv_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    notes: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)

    decisions: Mapped[List["DecisionLog"]] = relationship(
        "DecisionLog",
        back_populates="run",
        cascade="all, delete-orphan",
    )


class CVMetricRecord(Base):
    """
    Per-lane traffic telemetry produced by the Computer Vision subsystem
    (YOLOv8n + SORT + IPM homography).
    """

    __tablename__ = "cv_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    source: Mapped[str] = mapped_column(String(128), nullable=False, default="highway_mini.mp4")
    frame_index: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    lane_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    queue_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    queue_length_m: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    density: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)


class DecisionLog(Base):
    """
    Step-level log of RL controller decisions, Q-values, traffic state, and rewards
    executed in Eclipse SUMO via TraCI API.
    """

    __tablename__ = "decision_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("simulation_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False, index=True)
    sim_time_s: Mapped[float] = mapped_column(Float, nullable=False)
    control_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="dqn")

    active_direction: Mapped[str] = mapped_column(String(8), nullable=False)
    action: Mapped[int] = mapped_column(Integer, nullable=False)
    phase_switched: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    q_value_ns: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    q_value_ew: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    queue_vehicles: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    queue_length_m: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    max_queue_length_m: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    mean_waiting_time_s: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    waiting_pedestrians: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    new_stops: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    throughput: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    reward: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    state_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    run: Mapped["SimulationRun"] = relationship("SimulationRun", back_populates="decisions")