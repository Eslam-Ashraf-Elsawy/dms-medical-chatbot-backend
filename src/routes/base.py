import sqlalchemy as sa
from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import JSONResponse

from helpers.config import Settings, get_settings

base_router = APIRouter(tags=["base"])


@base_router.get("/")
@base_router.get("/api/v1/")
async def welcome(app_settings: Settings = Depends(get_settings)):
    """Service welcome endpoint returning metadata and discovery links."""
    return {
        "app_name": app_settings.APP_NAME,
        "app_version": app_settings.APP_VERSION,
        "health": "/api/v1/health",
        "docs": "/docs",
    }


@base_router.get("/health")
@base_router.get("/api/v1/health")
async def health_check(request: Request):
    """Liveness & readiness check verifying database, Qdrant vector DB, and active compute profile."""
    settings = request.app.state.settings
    compute_profile = request.app.state.compute_profile

    db_ok = False
    try:
        async with request.app.state.db_engine.connect() as conn:
            await conn.execute(sa.text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    qdrant_ok = False
    try:
        vdb = getattr(request.app.state, "vectordb_client", None)
        if vdb and vdb.client is not None:
            vdb.list_all_collections()
            qdrant_ok = True
    except Exception:
        qdrant_ok = False

    stt_client = getattr(request.app.state, "stt_client", None)
    all_ok = db_ok and qdrant_ok
    status_code = status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "ok" if all_ok else "degraded",
            "app_name": settings.APP_NAME,
            "app_version": settings.APP_VERSION,
            "database": {
                "dialect": settings.db_dialect,
                "connected": db_ok,
            },
            "vectordb": {
                "backend": settings.VECTOR_DB_BACKEND,
                "connected": qdrant_ok,
            },
            "compute": {
                "requested_mode": compute_profile.requested_mode,
                "active_device": compute_profile.active_device,
                "cuda_available": compute_profile.cuda_available,
                "requested_generation_backend": compute_profile.requested_generation_backend,
                "generation_backend": compute_profile.effective_generation_backend,
                "generation_model": compute_profile.generation_model_id,
                "generation_fallback_reason": compute_profile.generation_fallback_reason,
                "requested_embedding_backend": compute_profile.requested_embedding_backend,
                "embedding_backend": compute_profile.effective_embedding_backend,
                "embedding_model": compute_profile.embedding_model_id,
                "embedding_size": compute_profile.embedding_model_size,
                "embedding_fallback_reason": compute_profile.embedding_fallback_reason,
                "stt_backend": settings.STT_BACKEND,
                "stt_model": getattr(stt_client, "model_id", None) or compute_profile.whisper_model_id,
                "whisper_model": compute_profile.whisper_model_id,
                "whisper_compute_type": compute_profile.whisper_compute_type,
                "whisper_available": bool(stt_client and stt_client.is_available()),
            },
        },
    )
