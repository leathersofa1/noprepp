"""
NOPREPP — Database Configuration

SQLite database with SQLAlchemy ORM.
Phase 0: local file-based storage.
"""

import os
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import sessionmaker, DeclarativeBase

DATABASE_URL = os.environ.get("NOPREPP_DATABASE_URL", "sqlite:///noprepp.db")

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


class Base(DeclarativeBase):
    pass


def init_db():
    """Create all tables and apply migrations. Called on app startup."""
    Base.metadata.create_all(bind=engine)
    _apply_migrations()


def _apply_migrations():
    """
    Add columns that were introduced after the initial schema.

    SQLAlchemy's create_all() only creates new tables — it won't alter
    existing ones. This function checks for missing columns and adds
    them via ALTER TABLE so existing .db files stay compatible.
    """
    # Only run for SQLite backends
    if "sqlite" not in DATABASE_URL:
        return

    inspector = inspect(engine)

    # ── Migration: users.weight_config (added v0.8.0) ──
    if "users" in inspector.get_table_names():
        columns = [col["name"] for col in inspector.get_columns("users")]
        if "weight_config" not in columns:
            with engine.connect() as conn:
                conn.execute(text(
                    "ALTER TABLE users ADD COLUMN weight_config JSON "
                    "DEFAULT '{\"mode\": \"balanced\", \"lock_weights\": false}'"
                ))
                conn.commit()

    # ── Migration: projects.weight_config (added v0.9.3, Session 16) ──
    if "projects" in inspector.get_table_names():
        columns = [col["name"] for col in inspector.get_columns("projects")]
        if "weight_config" not in columns:
            with engine.connect() as conn:
                conn.execute(text(
                    "ALTER TABLE projects ADD COLUMN weight_config JSON "
                    "DEFAULT '{\"mode\": \"balanced\", \"lock_weights\": false}'"
                ))
                conn.commit()


def get_db():
    """Dependency injection for FastAPI routes."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
