import logging
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from controllers.ConversationController import ConversationController
from controllers.HospitalActionController import HospitalActionController
from controllers.IntentRouter import IntentRouter
from controllers.NLPController import NLPController
from helpers.compute import resolve_compute_profile
from helpers.config import get_settings
from helpers.middleware import (
    RequestIDMiddleware,
    SecurityHeadersMiddleware,
    StructuredJsonFormatter,
)
from models.database import build_async_engine, build_session_factory
from models.db_schemes import Base
from models.HospitalModel import HospitalModel
from models.SessionModel import SessionModel
from routes.base import base_router
from routes.chat import chat_router
from routes.hospital import hospital_router
from scripts.seed_and_index import seed_hospital_database
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.templates.template_parser import TemplateParser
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

    llm_factory = LLMProviderFactory(settings, compute_profile=compute_profile)

    generation_client = llm_factory.create(settings.GENERATION_BACKEND)
    if generation_client is not None:
        generation_client.set_generation_model(compute_profile.generation_model_id)
    app.state.generation_client = generation_client

    embedding_client = llm_factory.create(settings.EMBEDDING_BACKEND)
    if embedding_client is not None:
        embedding_client.set_embedding_model(
            model_id=settings.EMBEDDING_MODEL_ID,
            embedding_size=settings.EMBEDDING_MODEL_SIZE,
        )
    app.state.embedding_client = embedding_client

    vectordb_client = VectorDBProviderFactory(settings).create(settings.VECTOR_DB_BACKEND)
    vectordb_client.connect()
    app.state.vectordb_client = vectordb_client

    template_parser = TemplateParser(
        language=settings.PRIMARY_LANG,
        default_language=settings.DEFAULT_LANG,
    )
    app.state.template_parser = template_parser

    hospital_model = HospitalModel(session_factory=session_factory)
    session_model = SessionModel(session_factory=session_factory)
    app.state.hospital_model = hospital_model
    app.state.session_model = session_model

    nlp_controller = NLPController(
        vectordb_client=vectordb_client,
        embedding_client=embedding_client,
        generation_client=generation_client,
        template_parser=template_parser,
    )
    action_controller = HospitalActionController(hospital_model=hospital_model)
    intent_router = IntentRouter(generation_client=generation_client)
    conversation_controller = ConversationController(
        session_model=session_model,
        action_controller=action_controller,
        nlp_controller=nlp_controller,
        intent_router=intent_router,
        generation_client=generation_client,
        template_parser=template_parser,
    )
    app.state.nlp_controller = nlp_controller
    app.state.action_controller = action_controller
    app.state.intent_router = intent_router
    app.state.conversation_controller = conversation_controller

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
        expose_headers=["X-Session-ID", "X-Response-Type", "X-Intent", "X-Language"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    app.include_router(base_router)
    app.include_router(chat_router)
    app.include_router(hospital_router)
    return app


app = create_app()
