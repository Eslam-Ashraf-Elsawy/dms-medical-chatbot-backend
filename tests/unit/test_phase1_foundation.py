from unittest.mock import patch

import pytest
import sqlalchemy as sa
from httpx import ASGITransport, AsyncClient

from helpers.compute import resolve_compute_profile
from helpers.config import PROJECT_ROOT, Settings, get_settings
from helpers.exceptions import SessionConflictError
from main import create_app
from models.database import build_async_engine, build_session_factory, get_engine_args
from models.db_schemes import (
    Base,
    Branch,
    BranchSpecialization,
    Doctor,
    HospitalGroup,
    Specialization,
)
from models.HospitalModel import HospitalModel
from models.SessionModel import SessionModel


def test_settings_db_dialect_and_path_resolution(tmp_path, monkeypatch):
    cache_dir = tmp_path / "model_cache"
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("TORCH_HOME", raising=False)

    s_sqlite = Settings(
        DATABASE_URL="sqlite+aiosqlite:///./data/test.db",
        VECTOR_DB_PATH="./data/qdrant_db",
        MODEL_CACHE_DIR=str(cache_dir),
    )
    assert s_sqlite.db_dialect == "sqlite"
    assert s_sqlite.resolved_database_url.startswith(f"sqlite+aiosqlite:///{PROJECT_ROOT.as_posix()}/")
    assert str(PROJECT_ROOT) in s_sqlite.resolved_vector_db_path
    s_sqlite.configure_cache_env()
    assert cache_dir.exists()

    s_pg = Settings(
        DATABASE_URL="postgresql+asyncpg://u:p@localhost:5432/db",
        VECTOR_DB_PATH="http://qdrant:6333",
    )
    assert s_pg.db_dialect == "postgresql"
    assert s_pg.resolved_vector_db_path == "http://qdrant:6333"


def test_compute_resolver_cpu_gpu_and_fallback():
    s_cpu = Settings(COMPUTE_MODE="cpu", GENERATION_BACKEND="LOCAL")
    with patch("helpers.compute._detect_cuda_available", return_value=True):
        prof = resolve_compute_profile(s_cpu)
        assert prof.active_device == "cpu"
        assert prof.whisper_compute_type == "int8"
        assert prof.whisper_model_id == s_cpu.WHISPER_MODEL_CPU
        assert prof.effective_generation_backend == "LOCAL"
        assert prof.generation_model_id == s_cpu.LOCAL_MODEL_CPU

    s_gpu = Settings(COMPUTE_MODE="gpu", GENERATION_BACKEND="LOCAL")
    with patch("helpers.compute._detect_cuda_available", return_value=True):
        prof = resolve_compute_profile(s_gpu)
        assert prof.active_device == "cuda"
        assert prof.whisper_compute_type == "float16"
        assert prof.whisper_model_id == s_gpu.WHISPER_MODEL_GPU
        assert prof.generation_model_id == s_gpu.LOCAL_MODEL_GPU

    with patch("helpers.compute._detect_cuda_available", return_value=False):
        prof_fallback = resolve_compute_profile(s_gpu)
        assert prof_fallback.active_device == "cpu"
        assert prof_fallback.whisper_compute_type == "int8"


def test_engine_args_for_sqlite_vs_postgresql():
    sqlite_args = get_engine_args("sqlite+aiosqlite:///./data/test.db")
    assert "connect_args" in sqlite_args
    assert "pool_size" not in sqlite_args

    pg_args = get_engine_args("postgresql+asyncpg://user:pass@localhost:5432/dms")
    assert pg_args["pool_size"] == 10
    assert pg_args["pool_pre_ping"] is True


@pytest.mark.asyncio
async def test_hospital_and_session_models_sqlite_wal(tmp_path):
    db_file = tmp_path / "test_hospital.db"
    engine = build_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        res = await conn.execute(sa.text("PRAGMA journal_mode"))
        assert res.scalar().lower() == "wal"

    session_factory = build_session_factory(engine)

    async with session_factory() as db:
        hosp = HospitalGroup(
            code="test_group",
            name_en="Test Medical Group",
            name_ar="مجموعة الاختبار الطبية",
        )
        db.add(hosp)
        await db.flush()

        branch = Branch(
            hospital_id=hosp.id,
            code="cairo",
            name_en="Cairo",
            name_ar="القاهرة",
            city_en="Cairo",
            city_ar="القاهرة",
            address_en="12 Nasr City",
            address_ar="12 مدينة نصر",
        )
        spec = Specialization(
            code="neurology",
            name_en="Neurology",
            name_ar="المخ والأعصاب",
            aliases_json=["neuro", "أعصاب"],
        )
        db.add_all([branch, spec])
        await db.flush()

        db.add(BranchSpecialization(branch_id=branch.id, specialization_id=spec.id))
        doc = Doctor(
            code="doc_sarah",
            branch_id=branch.id,
            specialization_id=spec.id,
            name_en="Dr. Sarah Hassan",
            name_ar="د. سارة حسن",
            aliases_json=["Sarah", "سارة"],
            available_days=["Sun", "Tue"],
        )
        db.add(doc)
        await db.commit()

    hosp_model = HospitalModel(session_factory)
    branches = await hosp_model.list_branches()
    assert len(branches) == 1
    assert branches[0].hospital.name_en == "Test Medical Group"

    specs = await hosp_model.list_specializations(branch_id=branches[0].id)
    assert len(specs) == 1
    assert specs[0].name_en == "Neurology"

    doctors = await hosp_model.list_doctors(
        branch_id=branches[0].id, specialization_id=specs[0].id
    )
    assert len(doctors) == 1
    assert doctors[0].name_en == "Dr. Sarah Hassan"

    booking = await hosp_model.create_booking_record(
        booking_reference="BK-001",
        session_id="sess_1",
        hospital_id=branches[0].hospital_id,
        branch_id=branches[0].id,
        specialization_id=specs[0].id,
        doctor_id=doctors[0].id,
    )
    assert booking.booking_reference == "BK-001"

    sess_model = SessionModel(session_factory)
    sess = await sess_model.get_or_create_session("sess_1")
    assert sess.version == 0

    updated = await sess_model.append_turn(
        session_pk=sess.id,
        expected_version=0,
        user_content="I have a headache",
        assistant_content="Rest and hydrate.",
        active_language="en",
        slots_json={"recommended_specialty": "Neurology"},
        intent="medical_question",
        response_type="medical_answer",
    )
    assert updated.version == 1
    assert updated.messages_count == 2

    with pytest.raises(SessionConflictError):
        await sess_model.append_turn(
            session_pk=sess.id,
            expected_version=0,
            user_content="stale",
            assistant_content="stale",
            active_language="en",
            slots_json={},
        )

    await sess_model.append_turn(
        session_pk=sess.id,
        expected_version=1,
        user_content="Who is available in Cairo?",
        assistant_content='{"action": "list_doctors"}',
        active_language="en",
        slots_json={"branch": "Cairo", "recommended_specialty": "Neurology"},
        intent="list_doctors",
        response_type="action_json",
    )
    await sess_model.archive_and_update_summary(
        session_pk=sess.id,
        new_summary="Patient has headache; interested in Cairo Neurology.",
        keep_last_n=2,
    )
    active_msgs = await sess_model.get_active_messages(sess.id)
    all_msgs = await sess_model.get_all_messages(sess.id)
    assert len(active_msgs) == 2
    assert len(all_msgs) == 4

    await engine.dispose()


@pytest.mark.asyncio
async def test_base_endpoints_end_to_end(tmp_path, monkeypatch):
    db_file = tmp_path / "api_health.db"
    qdrant_dir = tmp_path / "qdrant_health"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("VECTOR_DB_PATH", str(qdrant_dir))
    monkeypatch.setenv("COMPUTE_MODE", "cpu")
    get_settings.cache_clear()

    app = create_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            for path in ("/", "/api/v1/"):
                root_resp = await client.get(path)
                assert root_resp.status_code == 200
                assert root_resp.json()["health"] == "/api/v1/health"

            for hpath in ("/health", "/api/v1/health"):
                resp = await client.get(hpath)
                assert resp.status_code == 200
                assert "X-Request-ID" in resp.headers
                assert "X-Process-Time-MS" in resp.headers
                assert resp.headers.get("X-Frame-Options") == "DENY"

                body = resp.json()
                assert body["status"] == "ok"
                assert body["database"]["dialect"] == "sqlite"
                assert body["database"]["connected"] is True
                assert body["vectordb"]["connected"] is True
                assert body["compute"]["active_device"] == "cpu"
                assert body["compute"]["whisper_compute_type"] == "int8"

    get_settings.cache_clear()
