"""
Application entry point for the Adaptive Traffic Control AI Assistant (FastAPI).
"""

import logging
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routers.cv_routes import router as cv_router
from api.routers.sumo_routes import router as sumo_router
from api.schemas import HealthResponse
from api.services import bridge_service, cv_service
from config import BASE_DIR
from db.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

STATIC_DIR = BASE_DIR / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initializes SQLite schema and preloads the trained DQN weights on startup;
    cleanly shuts down background CV workers and SUMO TraCI sessions on exit.
    """
    init_db()
    logger.info("SQLite database schema initialized.")

    try:
        bridge_service.ensure_agent_loaded()
        logger.info("Trained DQN agent loaded into memory.")
    except FileNotFoundError as exc:
        logger.warning("DQN model preload skipped: %s", exc)

    yield

    bridge_service.stop()
    cv_service.stop()
    logger.info("Application shutdown complete.")


app = FastAPI(
    title="ШІ-асистент моніторингу заторів та адаптивного регулювання дорожнього руху",
    description=(
        "Дворівнева програмна система: Рівень 1 (YOLOv8n + SORT + IPM-гомографія) "
        "та Рівень 2 (адаптивний контролер DQN + симулятор Eclipse SUMO через TraCI API)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(cv_router)
app.include_router(sumo_router)

if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def root_dashboard():
    index_file = STATIC_DIR / "index.html"
    if os.path.exists(index_file):
        return FileResponse(str(index_file))
    return {
        "service": "Adaptive Traffic Control AI Assistant",
        "docs_url": "/docs",
        "health_url": "/api/health",
    }


@app.get("/api/health", response_model=HealthResponse, tags=["Система"], summary="Стан підсистем")
def health_check():
    return HealthResponse(
        status="ok",
        cv_running=cv_service.is_running,
        sumo_connected=bridge_service.is_connected,
        agent_loaded=bridge_service.is_agent_loaded,
        database_ready=True,
    )


@app.get(
    "/api/benchmark/summary",
    response_model=List[Dict[str, Any]],
    tags=["Система"],
    summary="Зведена таблиця 3600-секундного бенчмарку (Static vs DQN)",
)
def get_benchmark_summary():
    return bridge_service.load_benchmark_summary()


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)