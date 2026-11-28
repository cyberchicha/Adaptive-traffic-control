"""
Thread-safe application services coordinating Level 1 (CV Stream),
Level 2 (DQN Agent + SUMO TraCI Bridge), and SQLite persistence.
"""

import csv
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

from config import (
    BASE_DIR,
    CALIBRATION_CONFIG_PATH,
    LANES_CONFIG_PATH,
    MODEL_WEIGHTS_PATH,
    MODELS_DIR,
    SUMO_CFG_PATH,
    TEST_VIDEO_PATH,
)
from core.cv.analyzer import TrafficAnalyzer
from core.cv.calibration import CameraCalibration
from core.cv.detector import VehicleDetector
from core.cv.lane_manager import LaneManager
from core.cv.tracker import VehicleTracker
from core.rl.agent import TrafficRLAgent
from core.simulation.traci_client import TraCIClient
from db.database import session_scope
from db.models import CVMetricRecord, DecisionLog, SimulationRun

logger = logging.getLogger(__name__)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class CVStreamService:
    """
    Background Computer Vision worker (YOLOv8n + SORT + IPM Homography).
    Continuously processes video frames, updates latest per-lane JSON metrics,
    encodes annotated JPEG frames for MJPEG streaming, and periodically logs
    telemetry snapshots to SQLite.
    """

    def __init__(self, db_log_every_n_frames: int = 15):
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._db_log_every_n_frames = max(1, int(db_log_every_n_frames))
        self._detector: Optional[VehicleDetector] = None

        self._running = False
        self._source_name = os.path.basename(str(TEST_VIDEO_PATH))
        self._frame_index = 0
        self._fps = 25.0
        self._updated_at: Optional[datetime] = None
        self._latest_lanes: Dict[str, Dict[str, float]] = {}
        self._latest_jpeg: Optional[bytes] = None
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def _ensure_detector(self) -> VehicleDetector:
        if self._detector is None:
            if not os.path.exists(MODEL_WEIGHTS_PATH):
                raise FileNotFoundError(f"YOLO weights not found: {MODEL_WEIGHTS_PATH}")
            self._detector = VehicleDetector(model_path=str(MODEL_WEIGHTS_PATH))
        return self._detector

    def start(
        self,
        video_path: Optional[str] = None,
        loop: bool = True,
        queue_speed_threshold_kmh: float = 5.0,
    ) -> Dict[str, Any]:
        with self._lock:
            if self._running:
                return self.get_latest_metrics()

            src_path = str(video_path or TEST_VIDEO_PATH)
            if not os.path.exists(src_path):
                raise FileNotFoundError(f"Video source not found: {src_path}")

            self._ensure_detector()
            self._source_name = os.path.basename(src_path)
            self._frame_index = 0
            self._last_error = None
            self._stop_event.clear()
            self._running = True

            self._thread = threading.Thread(
                target=self._run_loop,
                args=(src_path, loop, float(queue_speed_threshold_kmh)),
                name="cv-stream-worker",
                daemon=True,
            )
            self._thread.start()
            logger.info("CVStreamService started for source: %s", src_path)
            return self.get_latest_metrics()

    def stop(self) -> None:
        self._stop_event.set()
        thread = None
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)
        with self._lock:
            self._running = False
            self._thread = None
        logger.info("CVStreamService stopped.")

    def _annotate_frame(
        self,
        frame: np.ndarray,
        lane_manager: LaneManager,
        analyzer: TrafficAnalyzer,
        tracked_objects: np.ndarray,
        formatted_lanes: Dict[str, Dict[str, float]],
    ) -> np.ndarray:
        display = lane_manager.draw_lanes(frame, alpha=0.28)

        for obj in tracked_objects:
            x1, y1, x2, y2, track_id = map(int, obj[0:5])
            veh_info = analyzer.vehicle_data.get(track_id, {})
            spd = veh_info.get("speed_kmh")
            is_queued = spd is not None and spd <= analyzer.queue_speed_threshold_kmh

            box_color = (0, 60, 255) if is_queued else (0, 220, 80)
            cv2.rectangle(display, (x1, y1), (x2, y2), box_color, 2)

            label = f"ID:{track_id}"
            if spd is not None:
                label = f"{label} {spd:.0f}km/h"
            cv2.putText(
                display,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 255),
                2,
            )

        # Compact HUD panel in top-left corner
        cv2.rectangle(
            display,
            (12, 10),
            (330, 42 + 24 * max(1, len(formatted_lanes))),
            (20, 20, 25),
            -1,
        )
        cv2.putText(
            display,
            f"CV Telemetry | Frame {self._frame_index}",
            (22, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (255, 255, 255),
            2,
        )
        y_off = 56
        for lane_id, vals in formatted_lanes.items():
            txt = (
                f"{lane_id}: N={vals['queue_count']} | "
                f"L={vals['queue_length']:.1f}m | D={vals['density'] * 100:.1f}%"
            )
            cv2.putText(
                display,
                txt,
                (22, y_off),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 235, 255),
                1,
            )
            y_off += 24

        return display

    def _persist_metrics(self, frame_idx: int, formatted_lanes: Dict[str, Dict[str, float]]) -> None:
        try:
            with session_scope() as session:
                records = [
                    CVMetricRecord(
                        source=self._source_name,
                        frame_index=frame_idx,
                        lane_id=lane_id,
                        queue_count=int(vals["queue_count"]),
                        queue_length_m=float(vals["queue_length"]),
                        density=float(vals["density"]),
                    )
                    for lane_id, vals in formatted_lanes.items()
                ]
                session.add_all(records)
        except Exception as exc:
            logger.warning("Failed to persist CV metrics to SQLite: %s", exc)

    def _run_loop(self, src_path: str, loop: bool, queue_speed_threshold_kmh: float) -> None:
        cap = None
        try:
            calibrator = CameraCalibration(src_path)
            if not calibrator.load_calibration(CALIBRATION_CONFIG_PATH):
                raise RuntimeError(f"IPM calibration file not found: {CALIBRATION_CONFIG_PATH}")

            lane_manager = LaneManager(config_path=LANES_CONFIG_PATH)
            if not lane_manager.load_lanes():
                raise RuntimeError(f"Lanes config file not found: {LANES_CONFIG_PATH}")

            detector = self._ensure_detector()
            tracker = VehicleTracker(max_age=30, min_hits=3, iou_threshold=0.3)

            cap = cv2.VideoCapture(src_path)
            if not cap.isOpened():
                raise RuntimeError(f"Cannot open video source: {src_path}")

            actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
            if actual_fps <= 0 or np.isnan(actual_fps):
                actual_fps = 25.0

            analyzer = TrafficAnalyzer(
                lane_manager=lane_manager,
                calibrator=calibrator,
                fps=actual_fps,
                queue_speed_threshold_kmh=queue_speed_threshold_kmh,
            )

            with self._lock:
                self._fps = round(actual_fps, 2)

            frame_delay = 1.0 / min(actual_fps, 25.0)

            while not self._stop_event.is_set():
                t0 = time.perf_counter()
                ret, frame = cap.read()
                if not ret:
                    if loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        tracker = VehicleTracker(max_age=30, min_hits=3, iou_threshold=0.3)
                        analyzer = TrafficAnalyzer(
                            lane_manager=lane_manager,
                            calibrator=calibrator,
                            fps=actual_fps,
                            queue_speed_threshold_kmh=queue_speed_threshold_kmh,
                        )
                        continue
                    break

                detections = detector.detect(frame)
                tracked = tracker.update(detections)
                raw_metrics = analyzer.process_frame(tracked)
                formatted_lanes = TrafficRLAgent.format_analyzer_metrics(raw_metrics)

                with self._lock:
                    self._frame_index += 1
                    frame_idx = self._frame_index

                annotated = self._annotate_frame(frame, lane_manager, analyzer, tracked, formatted_lanes)
                ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                jpeg_bytes = encoded.tobytes() if ok else None

                with self._lock:
                    self._latest_lanes = formatted_lanes
                    self._updated_at = _utcnow()
                    if jpeg_bytes is not None:
                        self._latest_jpeg = jpeg_bytes

                if frame_idx % self._db_log_every_n_frames == 0:
                    self._persist_metrics(frame_idx, formatted_lanes)

                elapsed = time.perf_counter() - t0
                sleep_time = frame_delay - elapsed
                if sleep_time > 0:
                    self._stop_event.wait(sleep_time)

        except Exception as exc:
            logger.exception("Error inside CVStreamService loop: %s", exc)
            with self._lock:
                self._last_error = str(exc)
        finally:
            if cap is not None:
                cap.release()
            with self._lock:
                self._running = False

    def get_latest_metrics(self) -> Dict[str, Any]:
        with self._lock:
            lanes_copy = {k: dict(v) for k, v in self._latest_lanes.items()}
            total_q_veh = sum(int(v.get("queue_count", 0)) for v in lanes_copy.values())
            total_q_len = round(sum(float(v.get("queue_length", 0.0)) for v in lanes_copy.values()), 2)
            return {
                "running": self._running,
                "source": self._source_name,
                "frame_index": self._frame_index,
                "fps": self._fps,
                "updated_at": self._updated_at,
                "total_queue_vehicles": total_q_veh,
                "total_queue_length_m": total_q_len,
                "lanes": lanes_copy,
            }

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg


class BridgeCoordinatorService:
    """
    Central coordinator ("The Bridge") connecting the CV microservice,
    the trained DQN agent (TrafficRLAgent), Eclipse SUMO (TraCIClient),
    and SQLite telemetry logging.
    """

    def __init__(self, cv_service: CVStreamService):
        self._lock = threading.RLock()
        self._cv_service = cv_service
        self._client = TraCIClient(sumo_cfg_path=SUMO_CFG_PATH)
        self._agent = TrafficRLAgent(model_path=MODELS_DIR / "dqn_traffic_agent.zip")

        self._run_id: Optional[int] = None
        self._control_mode: str = "dqn"
        self._render_mode: str = "none"
        self._hybrid_cv: bool = False
        self._delta_time: int = 5
        self._step_interval_sec: float = 0.5
        self._latest_step: Optional[Dict[str, Any]] = None

        self._auto_stop_event = threading.Event()
        self._auto_thread: Optional[threading.Thread] = None
        self._auto_running = False

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._client.is_connected

    @property
    def is_agent_loaded(self) -> bool:
        return self._agent.is_loaded

    def ensure_agent_loaded(self) -> TrafficRLAgent:
        with self._lock:
            if not self._agent.is_loaded:
                self._agent.load()
            return self._agent

    def predict_from_metrics(
        self,
        lanes: Dict[str, Dict[str, float]],
        current_green_action: int = 0,
        use_cv_mapping: bool = True,
    ) -> Dict[str, Any]:
        agent = self.ensure_agent_loaded()
        state = agent.build_state_from_metrics(
            lane_metrics=lanes,
            current_green_action=current_green_action,
            use_cv_mapping=use_cv_mapping,
        )
        decision = agent.predict(state, current_green_action=current_green_action)
        return {
            "state_vector": [round(float(x), 4) for x in state.tolist()],
            "decision": decision,
        }

    def start(
        self,
        control_mode: str = "dqn",
        render_mode: str = "none",
        hybrid_cv: bool = False,
        auto_step: bool = False,
        delta_time: int = 5,
        step_interval_sec: float = 0.5,
        seed: Optional[int] = 42,
        notes: Optional[str] = None,
    ) -> Dict[str, Any]:
        self.stop()

        with self._lock:
            if control_mode == "dqn":
                self.ensure_agent_loaded()

            self._control_mode = control_mode
            self._render_mode = render_mode
            self._hybrid_cv = bool(hybrid_cv)
            self._delta_time = int(delta_time)
            self._step_interval_sec = float(step_interval_sec)
            self._latest_step = None

            self._client.connect(
                render_mode=render_mode,
                control_mode=control_mode,
                seed=seed,
            )

            with session_scope() as session:
                run = SimulationRun(
                    control_mode=control_mode,
                    hybrid_cv_enabled=self._hybrid_cv,
                    notes=notes,
                )
                session.add(run)
                session.flush()
                self._run_id = run.id

            if auto_step:
                self._start_auto_loop()

            logger.info(
                "BridgeCoordinatorService started: run_id=%s, mode=%s, render=%s, hybrid_cv=%s",
                self._run_id, control_mode, render_mode, hybrid_cv,
            )
            return self.get_status()

    def _start_auto_loop(self) -> None:
        self._auto_stop_event.clear()
        self._auto_running = True
        self._auto_thread = threading.Thread(
            target=self._auto_step_worker,
            name="sumo-bridge-worker",
            daemon=True,
        )
        self._auto_thread.start()

    def _auto_step_worker(self) -> None:
        while not self._auto_stop_event.is_set():
            try:
                step_data = self.step()
                if step_data["is_finished"]:
                    break
            except Exception as exc:
                logger.exception("Error in auto-step worker: %s", exc)
                break
            self._auto_stop_event.wait(self._step_interval_sec)

        with self._lock:
            self._auto_running = False

    def stop(self) -> Dict[str, Any]:
        self._auto_stop_event.set()
        thread = None
        with self._lock:
            thread = self._auto_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=5.0)

        with self._lock:
            self._auto_running = False
            self._auto_thread = None

            if self._client.is_connected:
                self._client.close()

            if self._run_id is not None:
                try:
                    with session_scope() as session:
                        run = session.get(SimulationRun, self._run_id)
                        if run is not None and run.ended_at is None:
                            run.ended_at = _utcnow()
                except Exception as exc:
                    logger.warning("Failed to update SimulationRun.ended_at: %s", exc)

            return self.get_status()

    def inject_vehicles(self, direction: str, count: int = 3) -> Dict[str, Any]:
        with self._lock:
            if not self._client.is_connected:
                raise RuntimeError("SUMO simulation is not running")
            ids = self._client.inject_vehicles(direction=direction, count=count)
            return {
                "direction": direction,
                "injected_count": len(ids),
                "vehicle_ids": ids,
            }

    def step(self, delta_time: Optional[int] = None) -> Dict[str, Any]:
        with self._lock:
            if not self._client.is_connected or self._run_id is None:
                raise RuntimeError("SUMO simulation is not running. Start a session first.")

            dt = int(delta_time or self._delta_time)
            state, _ = self._client.get_state_and_metrics()
            decision: Optional[Dict[str, Any]] = None

            if self._control_mode == "dqn":
                agent = self.ensure_agent_loaded()
                effective_state = state

                if self._hybrid_cv:
                    cv_snapshot = self._cv_service.get_latest_metrics()
                    cv_lanes = cv_snapshot.get("lanes", {})
                    if cv_lanes:
                        effective_state = agent.build_state_from_metrics(
                            lane_metrics=cv_lanes,
                            current_green_action=self._client.current_green_action,
                            base_state=state,
                            use_cv_mapping=True,
                        )

                decision = agent.predict(
                    effective_state,
                    current_green_action=self._client.current_green_action,
                )
                result = self._client.apply_action(decision["action"], delta_time=dt)
                action_logged = int(decision["action"])
                q_ns = float(decision["q_values"]["NS"])
                q_ew = float(decision["q_values"]["EW"])
            else:
                result = self._client.step_static(delta_time=dt)
                action_logged = -1
                q_ns = None
                q_ew = None

            m = result["metrics"]
            state_list = [round(float(x), 4) for x in result["state"].tolist()]

            step_payload: Dict[str, Any] = {
                "run_id": self._run_id,
                "sim_time": float(m["sim_time"]),
                "control_mode": self._control_mode,
                "hybrid_cv_enabled": self._hybrid_cv,
                "active_direction": str(m["active_direction"]),
                "sumo_phase": int(m["sumo_phase"]),
                "phase_switched": bool(result["phase_switched"]),
                "step_seconds": int(result["step_seconds"]),
                "queue_vehicles": float(result["step_avg_queue_vehicles"]),
                "queue_length_m": float(result["step_avg_queue_length_m"]),
                "max_queue_length_m": float(result["step_max_queue_length_m"]),
                "mean_waiting_time_s": float(result["step_mean_waiting_time_s"]),
                "waiting_pedestrians": float(result["step_avg_waiting_pedestrians"]),
                "new_stops": int(result["new_stops"]),
                "throughput": int(result["throughput"]),
                "reward": float(result["reward"]),
                "is_finished": bool(m["is_finished"]),
                "decision": decision,
                "lanes": m["lanes"],
                "state_vector": state_list,
            }

            # Persist step record to SQLite
            try:
                with session_scope() as session:
                    session.add(
                        DecisionLog(
                            run_id=self._run_id,
                            sim_time_s=step_payload["sim_time"],
                            control_mode=self._control_mode,
                            active_direction=step_payload["active_direction"],
                            action=action_logged,
                            phase_switched=step_payload["phase_switched"],
                            q_value_ns=q_ns,
                            q_value_ew=q_ew,
                            queue_vehicles=step_payload["queue_vehicles"],
                            queue_length_m=step_payload["queue_length_m"],
                            max_queue_length_m=step_payload["max_queue_length_m"],
                            mean_waiting_time_s=step_payload["mean_waiting_time_s"],
                            waiting_pedestrians=step_payload["waiting_pedestrians"],
                            new_stops=step_payload["new_stops"],
                            throughput=step_payload["throughput"],
                            reward=step_payload["reward"],
                            state_json=json.dumps(state_list),
                        )
                    )
            except Exception as exc:
                logger.warning("Failed to persist DecisionLog to SQLite: %s", exc)

            self._latest_step = step_payload
            return step_payload

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            sim_time = 0.0
            if self._latest_step is not None:
                sim_time = float(self._latest_step["sim_time"])
            return {
                "connected": self._client.is_connected,
                "auto_running": self._auto_running,
                "run_id": self._run_id,
                "control_mode": self._control_mode,
                "render_mode": self._render_mode,
                "hybrid_cv_enabled": self._hybrid_cv,
                "sim_time": sim_time,
                "latest_step": self._latest_step,
            }

    @staticmethod
    def load_benchmark_summary() -> List[Dict[str, Any]]:
        summary_path = BASE_DIR / "data" / "benchmark_summary.csv"
        if not os.path.exists(summary_path):
            return []
        rows: List[Dict[str, Any]] = []
        with open(summary_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                parsed: Dict[str, Any] = {}
                for k, v in row.items():
                    if k == "controller":
                        parsed[k] = v
                    else:
                        try:
                            parsed[k] = float(v)
                        except (TypeError, ValueError):
                            parsed[k] = v
                rows.append(parsed)
        return rows


# Application-wide singleton service instances
cv_service = CVStreamService(db_log_every_n_frames=15)
bridge_service = BridgeCoordinatorService(cv_service=cv_service)