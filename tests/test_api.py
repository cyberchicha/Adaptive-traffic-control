"""
End-to-end integration test for Stage 3: FastAPI REST API, CVStreamService,
BridgeCoordinatorService (DQN + TraCI), and SQLite persistence.
"""

import logging
import os
import sys
import time

from fastapi.testclient import TestClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from main import app


def main() -> None:
    logging.info("--- Stage 3 Test: Full FastAPI Integration Test ---")

    with TestClient(app) as client:
        # 1. Health check & Benchmark summary
        res = client.get("/api/health")
        assert res.status_code == 200, res.text
        health = res.json()
        assert health["status"] == "ok"
        assert health["database_ready"] is True
        assert health["agent_loaded"] is True
        logging.info("1/5 Health check OK: %s", health)

        bench_res = client.get("/api/benchmark/summary")
        assert bench_res.status_code == 200
        logging.info("Benchmark summary records loaded: %d", len(bench_res.json()))

        # 2. Direct DQN inference from CV JSON metrics
        predict_payload = {
            "lanes": {
                "lane_1": {"queue_count": 3, "queue_length": 18.0, "density": 0.45},
                "lane_2": {"queue_count": 2, "queue_length": 12.0, "density": 0.30},
                "lane_5": {"queue_count": 4, "queue_length": 25.0, "density": 0.65},
            },
            "current_green_action": 0,
            "use_cv_mapping": True,
        }
        res = client.post("/api/sumo/predict", json=predict_payload)
        assert res.status_code == 200, res.text
        pred = res.json()
        assert len(pred["state_vector"]) == 18
        assert pred["decision"]["action"] in (0, 1)
        logging.info(
            "2/5 Direct CV -> DQN inference OK: %s | Q=%s",
            pred["decision"]["decision_text"],
            pred["decision"]["q_values"],
        )

        # 3. Level 1: Start CV stream, wait for frames, verify JSON metrics
        res = client.post("/api/cv/start", json={"loop": True, "queue_speed_threshold_kmh": 5.0})
        assert res.status_code == 200, res.text

        cv_metrics = None
        for _ in range(30):
            time.sleep(0.3)
            m_res = client.get("/api/cv/metrics")
            assert m_res.status_code == 200
            cv_metrics = m_res.json()
            if cv_metrics["frame_index"] >= 15 and len(cv_metrics["lanes"]) > 0:
                break

        assert cv_metrics is not None and cv_metrics["frame_index"] > 0, "CV stream did not process frames"
        assert len(cv_metrics["lanes"]) > 0, "CV metrics returned empty lanes"
        logging.info(
            "3/5 CV stream OK: frame=%d, lanes=%d, source=%s",
            cv_metrics["frame_index"],
            len(cv_metrics["lanes"]),
            cv_metrics["source"],
        )

        # 4. Level 2 + Bridge: Start hybrid SUMO session, inject traffic, run 4 steps
        res = client.post(
            "/api/sumo/start",
            json={
                "control_mode": "dqn",
                "render_mode": "none",
                "hybrid_cv": True,
                "auto_step": False,
                "delta_time": 5,
                "seed": 42,
                "notes": "API integration test",
            },
        )
        assert res.status_code == 200, res.text
        status_data = res.json()
        assert status_data["connected"] is True
        run_id = status_data["run_id"]
        assert run_id is not None

        inj_res = client.post("/api/sumo/inject", json={"direction": "north", "count": 2})
        assert inj_res.status_code == 200, inj_res.text
        assert inj_res.json()["injected_count"] == 2

        for step_idx in range(1, 5):
            step_res = client.post("/api/sumo/step")
            assert step_res.status_code == 200, step_res.text
            st = step_res.json()
            assert len(st["state_vector"]) == 18
            assert st["decision"] is not None
            logging.info(
                "4/5 Bridge Step %d | t=%.1fs | dir=%s | %s | Q_veh=%.1f | R=%.2f",
                step_idx,
                st["sim_time"],
                st["active_direction"],
                st["decision"]["decision_text"],
                st["queue_vehicles"],
                st["reward"],
            )

        # 5. Verify SQLite history endpoints & clean stop
        hist_res = client.get(f"/api/sumo/history?run_id={run_id}&limit=10")
        assert hist_res.status_code == 200
        assert len(hist_res.json()) == 4

        runs_res = client.get("/api/sumo/runs?limit=5")
        assert runs_res.status_code == 200
        assert any(r["id"] == run_id for r in runs_res.json())

        stop_sumo = client.post("/api/sumo/stop")
        assert stop_sumo.status_code == 200
        assert stop_sumo.json()["connected"] is False

        stop_cv = client.post("/api/cv/stop")
        assert stop_cv.status_code == 200
        assert stop_cv.json()["running"] is False

        cv_hist_res = client.get("/api/cv/history?limit=10")
        assert cv_hist_res.status_code == 200
        logging.info(
            "5/5 Persistence & clean shutdown OK (sumo_logs=4, cv_logs=%d).",
            len(cv_hist_res.json()),
        )

    logging.info("ALL STAGE 3 API TESTS PASSED!")


if __name__ == "__main__":
    main()