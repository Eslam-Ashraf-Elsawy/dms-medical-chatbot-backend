import os
from typing import Any, AsyncGenerator, Dict

import sqlalchemy as sa
from sqlalchemy import event
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def _ensure_sqlite_dir(database_url: str) -> None:
    """Creates parent directories for file-backed SQLite URLs if they do not exist."""
    lower = database_url.lower()
    if "sqlite" not in lower or ":memory:" in lower:
        return
    if ":///" in database_url:
        db_path = database_url.split(":///", 1)[1].split("?", 1)[0]
        parent = os.path.dirname(db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)


def get_engine_args(database_url: str) -> Dict[str, Any]:
    """Returns dialect-specific engine configuration for SQLite vs PostgreSQL."""
    if "sqlite" in database_url.lower():
        return {
            "connect_args": {"timeout": 30},
            "echo": False,
        }
    return {
        "pool_size": 10,
        "max_overflow": 20,
        "pool_timeout": 30,
        "pool_recycle": 1800,
        "pool_pre_ping": True,
        "echo": False,
    }


def build_async_engine(database_url: str) -> AsyncEngine:
    """Creates a dialect-agnostic AsyncEngine with WAL optimization for SQLite."""
    _ensure_sqlite_dir(database_url)
    engine = create_async_engine(database_url, **get_engine_args(database_url))

    if "sqlite" in database_url.lower():

        @event.listens_for(engine.sync_engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    return engine


def build_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    """Creates an async_sessionmaker with expire_on_commit=False for FastAPI."""
    return async_sessionmaker(
        bind=engine,
        class_=AsyncSession,
        expire_on_commit=False,
        autocommit=False,
        autoflush=False,
    )


async def ensure_booking_columns(engine: AsyncEngine) -> None:
    """Safely add new columns to existing booking_records, chat_sessions, and branches tables."""
    table_columns = {
        "booking_records": {
            "tenant_id": "VARCHAR(64) NOT NULL DEFAULT 'default'",
            "patient_name": "VARCHAR(150)",
            "patient_phone": "VARCHAR(40)",
            "patient_age": "INTEGER",
            "patient_location": "VARCHAR(150)",
            "visit_type": "VARCHAR(32)",
            "preferred_day": "VARCHAR(40)",
            "preferred_date": "VARCHAR(20)",
        },
        "chat_sessions": {
            "title": "VARCHAR(120)",
        },
        "branches": {
            "country_en": "VARCHAR(100)",
            "country_ar": "VARCHAR(100)",
            "country_aliases_json": "JSON",
            "latitude": "FLOAT",
            "longitude": "FLOAT",
        },
    }
    async with engine.begin() as conn:
        dialect = engine.dialect.name.lower()
        added_booking_tenant = False
        for table_name, needed in table_columns.items():
            if "sqlite" in dialect:
                res = await conn.execute(sa.text(f"PRAGMA table_info({table_name})"))
                existing = {str(row[1]).lower() for row in res.fetchall()}
            else:
                res = await conn.execute(
                    sa.text(
                        "SELECT column_name FROM information_schema.columns "
                        f"WHERE table_name = '{table_name}'"
                    )
                )
                existing = {str(row[0]).lower() for row in res.fetchall()}

            for col_name, col_type in needed.items():
                if col_name not in existing:
                    await conn.execute(
                        sa.text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_type}")
                    )
                    if table_name == "booking_records" and col_name == "tenant_id":
                        added_booking_tenant = True

        # Backfill legacy booking_records.tenant_id from their owning chat_sessions
        if added_booking_tenant:
            await conn.execute(
                sa.text(
                    "UPDATE booking_records "
                    "SET tenant_id = COALESCE("
                    "  (SELECT cs.tenant_id FROM chat_sessions cs "
                    "   WHERE cs.session_id = booking_records.session_id LIMIT 1), "
                    "  'default'"
                    ") "
                    "WHERE tenant_id = 'default'"
                )
            )


async def get_db_session(
    session_factory: async_sessionmaker[AsyncSession],
) -> AsyncGenerator[AsyncSession, None]:
    """Yields a short-lived AsyncSession with automatic commit/rollback."""
    async with session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()
