import logging
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from controllers.ConversationController import ConversationController
from controllers.HospitalActionController import HospitalActionController
from controllers.IntentRouter import IntentRouter
from controllers.NLPController import NLPController
from controllers.VoiceController import VoiceController, build_domain_stt_prompt
from helpers.compute import resolve_compute_profile
from helpers.config import get_settings
from helpers.middleware import (
    RequestIDMiddleware,
    SecurityHeadersMiddleware,
    StructuredJsonFormatter,
)
from models.database import build_async_engine, build_session_factory, ensure_booking_columns
from models.db_schemes import Base
from models.HospitalModel import HospitalModel
from models.SessionModel import SessionModel
from models.WorkspaceModel import WorkspaceModel
from routes.base import base_router
from routes.chat import chat_router
from routes.hospital import hospital_router
from routes.voice import voice_router
from routes.workspace import workspace_router
from scripts.seed_and_index import seed_hospital_database
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.templates.template_parser import TemplateParser
from stores.stt.STTProviderFactory import STTProviderFactory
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
    await ensure_booking_columns(engine)

    async with engine.connect() as conn:
        await conn.execute(sa.text("SELECT 1"))

    await seed_hospital_database(session_factory)

    llm_factory = LLMProviderFactory(settings, compute_profile=compute_profile)

    generation_client = llm_factory.create(compute_profile.effective_generation_backend)
    if generation_client is not None:
        generation_client.set_generation_model(compute_profile.generation_model_id)
    app.state.generation_client = generation_client

    embedding_client = llm_factory.create(compute_profile.effective_embedding_backend)
    if embedding_client is not None:
        embedding_client.set_embedding_model(
            model_id=compute_profile.embedding_model_id,
            embedding_size=compute_profile.embedding_model_size,
        )
    app.state.embedding_client = embedding_client

    vectordb_client = VectorDBProviderFactory(settings).create(settings.VECTOR_DB_BACKEND)
    vectordb_client.connect()
    app.state.vectordb_client = vectordb_client

    indexed_dim = vectordb_client.get_collection_vector_size(NLPController.DEFAULT_COLLECTION)
    if indexed_dim is not None and indexed_dim != compute_profile.embedding_model_size:
        logger.warning(
            "[EmbedConfig] Qdrant collection '%s' is indexed with dim=%s, while active embedding "
            "model '%s' uses dim=%s. Run `python src/scripts/seed_and_index.py` to re-index.",
            NLPController.DEFAULT_COLLECTION,
            indexed_dim,
            compute_profile.embedding_model_id,
            compute_profile.embedding_model_size,
        )

    template_parser = TemplateParser(
        language=settings.PRIMARY_LANG,
        default_language=settings.DEFAULT_LANG,
    )
    app.state.template_parser = template_parser

    hospital_model = HospitalModel(session_factory=session_factory)
    session_model = SessionModel(session_factory=session_factory)
    workspace_model = WorkspaceModel(session_factory=session_factory)
    app.state.hospital_model = hospital_model
    app.state.session_model = session_model
    app.state.workspace_model = workspace_model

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

    stt_factory = STTProviderFactory(settings, compute_profile=compute_profile)
    stt_client = stt_factory.create()
    directory_snapshot = await action_controller.load_directory_snapshot()
    domain_stt_prompt = build_domain_stt_prompt(
        directory_snapshot,
        extra_prompt=settings.WHISPER_INITIAL_PROMPT,
        max_chars=settings.WHISPER_PROMPT_MAX_CHARS,
        colloquial_prompt=settings.WHISPER_COLLOQUIAL_PROMPT,
    )
    voice_controller = VoiceController(
        stt_client=stt_client,
        domain_prompt=domain_stt_prompt,
        generation_client=generation_client,
    )
    app.state.stt_client = stt_client
    app.state.voice_controller = voice_controller

    logger.info(
        "Initialized %s | db=%s | device=%s | llm=%s (%s) | embed=%s (%s) | whisper=%s (%s)",
        settings.APP_NAME,
        settings.db_dialect,
        compute_profile.active_device,
        compute_profile.effective_generation_backend,
        compute_profile.generation_model_id,
        compute_profile.effective_embedding_backend,
        compute_profile.embedding_model_id,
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
        expose_headers=["X-Session-ID", "X-Response-Type", "X-Intent", "X-Language", "X-Emergency"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(SecurityHeadersMiddleware)

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s: %s", request.method, request.url.path, exc)
        return JSONResponse(
            status_code=500,
            content={
                "detail": "Internal server error",
                "error_type": type(exc).__name__,
            },
        )

    app.include_router(base_router)
    app.include_router(chat_router)
    app.include_router(hospital_router)
    app.include_router(voice_router)
    app.include_router(workspace_router)
    return app


app = create_app()
