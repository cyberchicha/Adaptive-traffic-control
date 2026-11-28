"""
Unit & integration test for Stage 2: SQLite + SQLAlchemy persistence layer
(db/database.py and db/models.py).
"""

import json
import logging
import os
import sys
import tempfile

from sqlalchemy import create_engine, select
from sqlalchemy.orm import sessionmaker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from db.database import Base, init_db, session_scope
from db.models import CVMetricRecord, DecisionLog, SimulationRun


def main() -> None:
    logging.info("--- Stage 2 Test: SQLite + SQLAlchemy persistence layer ---")

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = os.path.join(tmp_dir, "test_traffic.db")
        test_engine = create_engine(
            f"sqlite:///{tmp_db}",
            connect_args={"check_same_thread": False},
        )
        TestSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

        # 1. Schema initialization
        init_db(target_engine=test_engine)
        table_names = set(Base.metadata.tables.keys())
        assert {"simulation_runs", "cv_metrics", "decision_logs"}.issubset(table_names)
        logging.info(f"Tables initialized: {sorted(table_names)}")

        # 2. Insert SimulationRun, CVMetricRecord, and DecisionLog
        with session_scope(TestSession) as session:
            run = SimulationRun(
                control_mode="dqn",
                hybrid_cv_enabled=True,
                notes="Integration test run",
            )
            session.add(run)
            session.flush()
            run_id = run.id

            session.add_all([
                CVMetricRecord(
                    source="highway_mini.mp4",
                    frame_index=120,
                    lane_id="lane_2",
                    queue_count=2,
                    queue_length_m=12.5,
                    density=0.0634,
                ),
                CVMetricRecord(
                    source="highway_mini.mp4",
                    frame_index=120,
                    lane_id="lane_5",
                    queue_count=0,
                    queue_length_m=0.0,
                    density=0.0270,
                ),
            ])

            session.add(
                DecisionLog(
                    run_id=run_id,
                    sim_time_s=33.0,
                    control_mode="dqn",
                    active_direction="EW",
                    action=1,
                    phase_switched=True,
                    q_value_ns=-58.12,
                    q_value_ew=-54.05,
                    queue_vehicles=2.8,
                    queue_length_m=14.0,
                    max_queue_length_m=10.0,
                    mean_waiting_time_s=2.4,
                    waiting_pedestrians=4.0,
                    new_stops=2,
                    throughput=6,
                    reward=-2.61,
                    state_json=json.dumps([0.0] * 16 + [0.0, 1.0]),
                )
            )

        # 3. Verify read-back and foreign key relationship
        with session_scope(TestSession) as session:
            loaded_run = session.get(SimulationRun, run_id)
            assert loaded_run is not None
            assert loaded_run.control_mode == "dqn"
            assert loaded_run.hybrid_cv_enabled is True
            assert len(loaded_run.decisions) == 1
            assert loaded_run.decisions[0].phase_switched is True
            assert loaded_run.decisions[0].throughput == 6

            cv_rows = session.scalars(select(CVMetricRecord)).all()
            assert len(cv_rows) == 2
            logging.info(
                f"Verified read-back: run_id={loaded_run.id}, "
                f"decisions={len(loaded_run.decisions)}, cv_rows={len(cv_rows)}"
            )

        test_engine.dispose()

    # 4. Initialize production SQLite database schema
    init_db()
    logging.info("Production SQLite database schema initialized successfully.")
    logging.info("ALL STAGE 2 TESTS PASSED!")


if __name__ == "__main__":
    main()