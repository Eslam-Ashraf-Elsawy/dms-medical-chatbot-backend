import logging
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from helpers.compute import resolve_compute_profile
from helpers.config import get_settings
from helpers.middleware import (
    RequestIDMiddleware,
    SecurityHeadersMiddleware,
    StructuredJsonFormatter,
)
from models.database import build_async_engine, build_session_factory
from models.db_schemes import Base
from routes.base import base_router
from scripts.seed_and_index import seed_hospital_database
from stores.llm.providers.LocalFastEmbedProvider import LocalFastEmbedProvider
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory

logger = logging.getLogger("dms_medical")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    compute_profile = resolve_compute_profile(settings)

    app.state.settings = settings
    app.state.compute_profile = compute_profile

    engine = build_async_engine(settings.resolved_database_url)
    session_factory = build_session_factory(engine)
    app.state.db_engine = engine
    app.state.db_session_factory = session_factory

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with engine.connect() as conn:
        await conn.execute(sa.text("SELECT 1"))

    await seed_hospital_database(session_factory)

    embedding_client = LocalFastEmbedProvider(
        device=compute_profile.embedding_device,
        cache_dir=settings.MODEL_CACHE_DIR,
        default_input_max_characters=settings.INPUT_DEFAULT_MAX_CHARACTERS,
    )
    embedding_client.set_embedding_model(
        model_id=settings.EMBEDDING_MODEL_ID,
        embedding_size=settings.EMBEDDING_MODEL_SIZE,
    )
    app.state.embedding_client = embedding_client

    vectordb_client = VectorDBProviderFactory(settings).create(settings.VECTOR_DB_BACKEND)
    vectordb_client.connect()
    app.state.vectordb_client = vectordb_client

    logger.info(
        "Initialized %s | db=%s | device=%s | llm=%s (%s) | embed=%s | whisper=%s (%s)",
        settings.APP_NAME,
        settings.db_dialect,
        compute_profile.active_device,
        settings.GENERATION_BACKEND,
        compute_profile.generation_model_id,
        settings.EMBEDDING_MODEL_ID,
        compute_profile.whisper_model_id,
        compute_profile.whisper_compute_type,
    )

    yield

    vectordb_client.disconnect()
    await engine.dispose()
    logger.info("Disposed database and vector store cleanly.")


def create_app() -> FastAPI:
    settings = get_settings()

    if settings.APP_ENV.lower() == "production":
        formatter = StructuredJsonFormatter()
        for handler in logging.getLogger("uvicorn.error").handlers:
            handler.setFormatter(formatter)

    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        lifespan=lifespan,
    )

    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in (settings.ALLOWED_CORS_ORIGINS or "").split(",")
        if origin.strip()
    ]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    app.include_router(base_router)
    return app


app = create_app()
