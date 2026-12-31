import json

import pytest
import sqlalchemy as sa
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from controllers.ConversationController import ConversationController
from controllers.HospitalActionController import HospitalActionController
from controllers.IntentRouter import IntentRouter, IntentType
from controllers.NLPController import NLPController
from helpers.config import get_settings
from helpers.entity_matcher import DirectoryMatcher
from models.database import build_async_engine, build_session_factory
from models.db_schemes import Base, BookingRecord
from models.HospitalModel import HospitalModel
from models.SessionModel import SessionModel
from routes.base import base_router
from routes.chat import chat_router
from routes.hospital import hospital_router
from scripts.seed_and_index import seed_hospital_database
from stores.llm.LLMEnums import OpenAIEnums
from stores.llm.templates.template_parser import TemplateParser
from stores.vectordb.VectorDBInterface import RetrievedDocument


class _FakeLLM:
    enums = OpenAIEnums

    def __init__(self, router_map=None, medical_reply="Please rest, stay hydrated, and consider booking with our Neurology clinic."):
        self.router_map = router_map or {}
        self.medical_reply = medical_reply
        self.model_id = "fake-qwen"

    def set_generation_model(self, model_id: str):
        self.model_id = model_id

    def process_text(self, text: str) -> str:
        return (text or "")[:4000]

    def construct_prompt(self, prompt: str, role: str):
        return {"role": role, "content": prompt}

    def generate_text(
        self,
        prompt: str,
        chat_history=None,
        max_output_tokens=None,
        temperature=None,
        usage_out=None,
        model_id=None,
        request_id=None,
        response_format=None,
        **kwargs,
    ):
        if usage_out is not None:
            usage_out.update({"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80})

        if response_format and response_format.get("type") == "json_object":
            for key, payload in self.router_map.items():
                if key.lower() in prompt.lower():
                    return json.dumps(payload, ensure_ascii=False)
            return None

        if "Older messages to condense" in prompt:
            return "Patient discussed severe headache and inquired about Cairo Neurology booking."

        # Detect Arabic user query cleanly for mock medical answers
        if any("\u0600" <= ch <= "\u06FF" for ch in prompt):
            return "ننصحك بالراحة وشرب السوائل ومراجعة عيادة المخ والأعصاب، وهل تود حجز موعد مع أحد أطبائنا؟"
        return self.medical_reply


class _FakeEmbed:
    def embed_text(self, text, document_type=None, **kwargs):
        return [0.1] * 8


class _FakeVectorDB:
    def search_by_vector(self, collection_name, vector, limit=4, score_threshold=0.0):
        return [
            RetrievedDocument(
                text="Persistent headache with fever >24h warrants Neurology or Internal Medicine evaluation.",
                score=0.82,
                metadata={"source": "neurology_headache_dizziness.md", "section": "Headache"},
            )
        ]


async def _setup_test_env(tmp_path, router_map=None):
    db_file = tmp_path / "phase4_test.db"
    engine = build_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    session_factory = build_session_factory(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await seed_hospital_database(session_factory)

    hospital_model = HospitalModel(session_factory)
    session_model = SessionModel(session_factory)
    action_ctrl = HospitalActionController(hospital_model)
    fake_llm = _FakeLLM(router_map=router_map)
    parser = TemplateParser(language="en", default_language="en")
    nlp_ctrl = NLPController(
        vectordb_client=_FakeVectorDB(),
        embedding_client=_FakeEmbed(),
        generation_client=fake_llm,
        template_parser=parser,
    )
    router = IntentRouter(generation_client=fake_llm)
    conv_ctrl = ConversationController(
        session_model=session_model,
        action_controller=action_ctrl,
        nlp_controller=nlp_ctrl,
        intent_router=router,
        generation_client=fake_llm,
        template_parser=parser,
    )
    return engine, session_factory, hospital_model, session_model, action_ctrl, router, conv_ctrl


@pytest.mark.asyncio
async def test_directory_matcher_precision_and_arabic_normalization(tmp_path):
    engine, _, _, _, action_ctrl, _, _ = await _setup_test_env(tmp_path)
    try:
        snap = await action_ctrl.load_directory_snapshot()

        # Longest match wins: New Cairo != Cairo
        assert DirectoryMatcher.match_branch("New Cairo branch", snap.branches).code == "new_cairo"
        assert DirectoryMatcher.match_branch("فرع التجمع الخامس", snap.branches).code == "new_cairo"
        assert DirectoryMatcher.match_branch("القاهره", snap.branches).code == "cairo"

        # Word-boundary protection: 'ent' must NOT match inside 'patient'
        assert DirectoryMatcher.match_specialization("patient symptoms", snap.specializations) is None
        assert DirectoryMatcher.match_specialization("ENT clinic", snap.specializations).code == "ent"
        assert DirectoryMatcher.match_specialization("المخ والأعصاب", snap.specializations).code == "neurology"

        # Doctor honorific stripping + Arabic matching
        sarah = DirectoryMatcher.find_matching_doctors("د. سارة حسن", snap.doctors)
        assert len(sarah) == 1
        assert sarah[0].code == "doc_sarah_hassan"

        # Typo recovery for close specialty typos while still rejecting invalid branches
        assert DirectoryMatcher.match_specialization("corthopedics", snap.specializations).code == "orthopedics"
        assert DirectoryMatcher.match_branch("Dubai", snap.branches) is None
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_intent_router_strict_separation_and_fallback(tmp_path):
    engine, _, _, _, action_ctrl, router, _ = await _setup_test_env(
        tmp_path,
        router_map={
            "Dubai branch": {
                "intent": "list_specializations",
                "branch": "Dubai",
                "standalone_query": "List specializations in Dubai branch",
            }
        },
    )
    try:
        snap = await action_ctrl.load_directory_snapshot()

        # Symptom message -> deterministic fallback keeps MEDICAL_QUESTION
        r_med = router.route("I have had a severe headache and fever for two days", snap)
        assert r_med.intent == IntentType.MEDICAL_QUESTION

        # Unrecognized branch via LLM extraction is preserved for DB verification
        r_dubai = router.route("What specializations are at the Dubai branch?", snap)
        assert r_dubai.intent == IntentType.LIST_SPECIALIZATIONS
        assert r_dubai.branch_query == "Dubai"

        # Arabic doctors lookup
        r_docs = router.route("مين دكاترة القلب في فرع الرياض؟", snap)
        assert r_docs.intent == IntentType.LIST_DOCTORS
        assert r_docs.language == "ar"
        assert r_docs.branch_query == "riyadh"
        assert r_docs.specialty_query == "cardiology"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_verified_booking_and_anti_hallucination_guard(tmp_path):
    engine, session_factory, _, _, action_ctrl, _, conv_ctrl = await _setup_test_env(tmp_path)
    try:
        # Turn 1: Medical headache question -> sets suggested_specialty_code=neurology
        p1, m1 = await conv_ctrl.process_message(
            message="I have a severe headache and fever for two days",
            session_id="sess_booking_flow",
        )
        assert set(p1.keys()) == {"answer"}
        assert m1["response_type"] == "text"

        # Turn 2: Partial booking ("Yes, book in Cairo") -> needs_clarification with Cairo Neurology doctors
        p2, m2 = await conv_ctrl.process_message(
            message="Yes, I want to book at the Cairo branch",
            session_id="sess_booking_flow",
        )
        assert "answer" not in p2
        assert p2["action"] == "book_appointment"
        assert p2["status"] == "needs_clarification"
        assert any("Sarah Hassan" in d["name"] for d in p2["candidates"]["doctors"])

        # Turn 3: Name doctor -> verified booking persisted in BookingRecord
        p3, m3 = await conv_ctrl.process_message(
            message="Book with Dr. Sarah Hassan",
            session_id="sess_booking_flow",
        )
        assert "answer" not in p3
        assert p3["action"] == "book_appointment"
        assert p3["status"] == "verified"
        assert p3["doctor_name"] == "Dr. Sarah Hassan"
        assert p3["specialty"] == "Neurology"
        assert p3["branch"] == "Cairo"
        assert "Cairo Branch" in p3["hospital"]
        assert p3["booking_reference"].startswith("NILE-")

        async with session_factory() as db:
            res = await db.execute(sa.select(BookingRecord))
            records = list(res.scalars().all())
            assert len(records) == 1
            assert records[0].booking_reference == p3["booking_reference"]

        # Negative test: Doctor mismatch (Dr. Sarah Hassan is in Cairo, NOT Riyadh)
        snap = await action_ctrl.load_directory_snapshot()
        mismatch_payload, _ = await action_ctrl.book_appointment(
            session_id="sess_mismatch",
            snapshot=snap,
            doctor_query="Dr. Sarah Hassan",
            specialty_query=None,
            branch_query="Riyadh",
            patient_note=None,
            slots={},
            lang="en",
        )
        assert mismatch_payload["status"] == "verification_mismatch"
        assert mismatch_payload["doctor_actual_branch"] == "Cairo"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_switching_doctors_after_completed_booking_does_not_leak_specialty(tmp_path):
    engine, _, _, _, _, _, conv_ctrl = await _setup_test_env(
        tmp_path,
        router_map={
            "طارق منصور": {
                "intent": "book_appointment",
                "doctor_name": "د. طارق منصور",
                "specialty": "Cardiology",
                "branch": "Cairo",
                "standalone_query": "احجز مع دكتور طارق منصور",
            }
        },
    )
    try:
        # 1) Look up Cardiology doctors in Cairo
        p_lookup, _ = await conv_ctrl.process_message(
            message="مين دكاترة القلب في فرع القاهرة؟",
            session_id="sess_ar_switch",
        )
        assert p_lookup["action"] == "list_doctors"

        # 2) Book Cardiology doctor in Cairo
        p_first, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور أحمد المصري",
            session_id="sess_ar_switch",
        )
        assert p_first["status"] == "verified"
        assert p_first["doctor_name"] == "د. أحمد المصري"

        # 3) Switch to a Neurology doctor in same session without mentioning specialty
        p_second, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور",
            session_id="sess_ar_switch",
        )
        assert p_second["action"] == "book_appointment"
        assert p_second["status"] == "verified"
        assert p_second["doctor_name"] == "د. طارق منصور"
        assert p_second["specialty"] == "المخ والأعصاب"

        # 4) Even if an earlier booking had a pending mismatch, naming a valid doctor directly recovers cleanly
        p_mismatch, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور في القلب",
            session_id="sess_ar_recover",
        )
        assert p_mismatch["status"] == "verification_mismatch"
        p_recover, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور",
            session_id="sess_ar_recover",
        )
        assert p_recover["status"] == "verified"
        assert p_recover["specialty"] == "المخ والأعصاب"

        # 5) Review existing bookings in sess_ar_switch (both Cardiology and Neurology bookings)
        p_bookings, m_bookings = await conv_ctrl.process_message(
            message="ممكن نراجع مع بعض أنا حجزت إيه بالضبط؟",
            session_id="sess_ar_switch",
        )
        assert "answer" not in p_bookings
        assert m_bookings["response_type"] == "action"
        assert p_bookings["action"] == "list_bookings"
        assert p_bookings["bookings_count"] == 2
        doc_names = [b["doctor_name"] for b in p_bookings["bookings"]]
        assert "د. أحمد المصري" in doc_names
        assert "د. طارق منصور" in doc_names
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_conversational_recall_without_rag_failure(tmp_path):
    engine, _, _, _, _, _, conv_ctrl = await _setup_test_env(
        tmp_path,
        router_map={
            "symptoms did I mention": {
                "intent": "greeting_or_other",
                "standalone_query": "What symptoms did the patient mention earlier?",
            }
        },
    )
    try:
        p1, _ = await conv_ctrl.process_message(
            message="I have had a severe headache and fever for two days",
            session_id="sess_recall",
        )
        assert "answer" in p1

        p2, m2 = await conv_ctrl.process_message(
            message="What symptoms did I mention earlier?",
            session_id="sess_recall",
        )
        assert set(p2.keys()) == {"answer"}
        assert m2["response_type"] == "text"
        assert m2["intent"] == "greeting_or_other"
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_phase4_fastapi_endpoints_and_window_summarization(tmp_path, monkeypatch):
    engine, _, hospital_model, session_model, action_ctrl, router, conv_ctrl = await _setup_test_env(
        tmp_path
    )
    settings = get_settings()
    monkeypatch.setattr(settings, "CONVERSATION_MAX_MESSAGES_BEFORE_SUMMARY", 4)
    monkeypatch.setattr(settings, "CONVERSATION_WINDOW_SIZE", 2)

    app = FastAPI()
    app.state.settings = settings
    app.state.hospital_model = hospital_model
    app.state.session_model = session_model
    app.state.action_controller = action_ctrl
    app.state.intent_router = router
    app.state.conversation_controller = conv_ctrl
    app.include_router(base_router)
    app.include_router(chat_router)
    app.include_router(hospital_router)

    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # 1) Strict medical JSON shape
            r1 = await client.post("/api/v1/chat", json={"message": "I have fever and headache"})
            assert r1.status_code == 200
            sid = r1.headers["x-session-id"]
            assert r1.headers["x-response-type"] == "text"
            assert list(r1.json().keys()) == ["answer"]

            # 2) Strict lookup JSON shape (Doctors in Riyadh Cardiology)
            r2 = await client.post(
                "/api/v1/chat",
                json={"session_id": sid, "message": "Who are the cardiologists at the Riyadh branch?"},
            )
            assert r2.status_code == 200
            d2 = r2.json()
            assert "answer" not in d2
            assert d2["action"] == "list_doctors"
            assert d2["branch"] == "Riyadh"
            assert d2["specialty"] == "Cardiology"
            assert any(d["name"] == "Dr. Khalid Al-Mansouri" for d in d2["doctors"])

            # 3) Sliding window summarization triggered cleanly after 2 turns (4 messages >= 4)
            s_detail = await client.get(f"/api/v1/sessions/{sid}")
            assert s_detail.status_code == 200
            sd = s_detail.json()
            assert sd["summary"] is not None
            assert sd["messages_count"] == 2
            assert sd["total_messages_count"] == 4

            # 4) Hospital directory endpoints
            branches_res = await client.get("/api/v1/hospital/branches")
            assert branches_res.status_code == 200
            assert len(branches_res.json()["branches"]) == 4

            specs_res = await client.get("/api/v1/hospital/specializations?branch=Alexandria")
            assert specs_res.status_code == 200
            assert len(specs_res.json()["specializations"]) == 6

            # 5) Delete session lifecycle
            del_res = await client.delete(f"/api/v1/sessions/{sid}")
            assert del_res.status_code == 200
            assert (await client.get(f"/api/v1/sessions/{sid}")).status_code == 404
    finally:
        await engine.dispose()
