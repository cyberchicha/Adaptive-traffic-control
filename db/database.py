"""
Database engine and session management (SQLite + SQLAlchemy 2.0).
"""

import os
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from config import DB_PATH


class Base(DeclarativeBase):
    """Base declarative class for all ORM models."""
    pass


def _build_database_url(db_path=DB_PATH) -> str:
    os.makedirs(os.path.dirname(str(db_path)), exist_ok=True)
    return f"sqlite:///{db_path}"


DATABASE_URL = _build_database_url(DB_PATH)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db(target_engine=engine) -> None:
    """
    Creates all database tables if they do not yet exist.
    """
    import db.models  # noqa: F401 - ensures ORM models are registered on Base.metadata
    Base.metadata.create_all(bind=target_engine)


def get_db() -> Generator[Session, None, None]:
    """
    FastAPI dependency yielding a scoped SQLAlchemy session.
    """
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


@contextmanager
def session_scope(session_factory=SessionLocal) -> Generator[Session, None, None]:
    """
    Context manager for background workers, bridge scripts, and tests.
    """
    session = session_factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()