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
    action_ctrl.app_settings = action_ctrl.app_settings.model_copy(
        update={"BOOKING_REQUIRE_PATIENT_DETAILS": True}
    )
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

        # Turn 3a: Naming doctor alone triggers Booking Validation Gate (requires name, mobile, visit_type, available day)
        p3_gate, _ = await conv_ctrl.process_message(
            message="Book with Dr. Sarah Hassan",
            session_id="sess_booking_flow",
        )
        assert "answer" not in p3_gate
        assert p3_gate["action"] == "book_appointment"
        assert p3_gate["status"] == "needs_clarification"
        assert p3_gate["resolved_slots"]["doctor_name"] == "Dr. Sarah Hassan"
        assert set(p3_gate["missing_fields"]) >= {
            "patient_name",
            "patient_phone",
            "visit_type",
            "preferred_day",
        }

        # Turn 3b: Providing mandatory patient details & available day -> verified booking persisted in BookingRecord
        p3, m3 = await conv_ctrl.process_message(
            message=(
                "Book with Dr. Sarah Hassan on Sunday, Patient Name: Sara Ali, "
                "Phone: 01012345678, First Visit"
            ),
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
        assert all(
            d["specialty"] == "Neurology" for d in mismatch_payload["candidates"]["doctors"]
        )

        # Normalization test: ISO date passed inside preferred_day converts to canonical weekday name
        from controllers.IntentRouter import IntentRouter

        assert IntentRouter._normalize_preferred_day("2027-01-04", None, "2027-01-04") == "Monday"
        assert IntentRouter._normalize_preferred_day("2027-01-04", "Monday", "2027-01-04") == "Monday"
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

        # 2) Book Cardiology doctor in Cairo (Dr. Ahmed El-Masry works Saturday/Monday/Wednesday)
        p_first, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور أحمد المصري يوم السبت، الاسم: إسلام أشرف، الهاتف: 01012345678، كشف جديد",
            session_id="sess_ar_switch",
        )
        assert p_first["status"] == "verified"
        assert p_first["doctor_name"] == "د. أحمد المصري"

        # 3) Switch to a Neurology doctor in same session without mentioning specialty (Dr. Tarek Mansour: Monday/Wednesday)
        p_second, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور يوم الاثنين، الاسم: إسلام أشرف، الهاتف: 01012345678، استشارة",
            session_id="sess_ar_switch",
        )
        assert p_second["action"] == "book_appointment"
        assert p_second["status"] == "verified"
        assert p_second["doctor_name"] == "د. طارق منصور"
        assert p_second["specialty"] == "المخ والأعصاب"

        # 4) Even if an earlier booking had a pending mismatch, naming a valid doctor directly recovers cleanly
        #    (running under a separate tenant_id also verifies zero cross-tenant booking leakage in step 5)
        p_mismatch, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور في القلب",
            session_id="sess_ar_recover",
            tenant_id="tenant_recover",
        )
        assert p_mismatch["status"] == "verification_mismatch"
        p_recover, _ = await conv_ctrl.process_message(
            message="احجز مع دكتور طارق منصور يوم الأربعاء، الاسم: أحمد علي، الهاتف: 01112345678، متابعة",
            session_id="sess_ar_recover",
            tenant_id="tenant_recover",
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
            assert len(branches_res.json()["branches"]) == 6

            specs_res = await client.get("/api/v1/hospital/specializations?branch=Alexandria")
            assert specs_res.status_code == 200
            assert len(specs_res.json()["specializations"]) == 6

            # 5) Delete session lifecycle
            del_res = await client.delete(f"/api/v1/sessions/{sid}")
            assert del_res.status_code == 200
            assert (await client.get(f"/api/v1/sessions/{sid}")).status_code == 404
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_progressive_booking_branch_specialty_doctor_and_patient_details(tmp_path):
    engine, _, _, _, _, _, conv_ctrl = await _setup_test_env(tmp_path)
    try:
        # 1) Booking without branch or specialty asks ONLY for branches (never dumps random Cairo doctors)
        p1, _ = await conv_ctrl.process_message(
            message="I want to book an appointment",
            session_id="sess_prog",
        )
        assert p1["action"] == "book_appointment"
        assert p1["status"] == "needs_clarification"
        assert len(p1["candidates"]["branches"]) == 6
        assert p1["candidates"]["specializations"] == []
        assert p1["candidates"]["doctors"] == []

        # 2) Selecting Cairo without specialty shows Cairo specializations FIRST (still no doctors dump)
        p2, _ = await conv_ctrl.process_message(
            message="Book at the Cairo branch",
            session_id="sess_prog",
        )
        assert p2["status"] == "needs_clarification"
        assert p2["candidates"]["branches"] == []
        assert "Cardiology" in p2["candidates"]["specializations"]
        assert p2["candidates"]["doctors"] == []

        # 3) Selecting Cardiology shows ONLY Cairo Cardiology doctors
        p3, _ = await conv_ctrl.process_message(
            message="Cardiology",
            session_id="sess_prog",
        )
        assert p3["status"] == "needs_clarification"
        assert len(p3["candidates"]["doctors"]) >= 1
        assert all(d["specialty"] == "Cardiology" and d["branch"] == "Cairo" for d in p3["candidates"]["doctors"])

        # 4) Booking with doctor + patient name/phone/day/age/location/visit_type stores verified patient details
        from datetime import date, timedelta

        def _next_weekday_iso(target_weekday: int, min_offset: int = 2) -> str:
            d = date.today() + timedelta(days=min_offset)
            while d.weekday() != target_weekday:
                d += timedelta(days=1)
            return d.isoformat()

        # Python weekday: Monday=0 .. Sunday=6, Tuesday=1
        future_date = _next_weekday_iso(6, min_offset=2)
        near_date = (date.today() + timedelta(days=1)).isoformat()

        p4, _ = await conv_ctrl.process_message(
            message=(
                f"Book with Dr. Mona Fathy on Sunday {future_date}, "
                "Patient Name: Eslam Ashraf, 01012345678, Age: 29, Location: Nasr City, First Visit"
            ),
            session_id="sess_prog",
        )
        assert p4["status"] == "verified"
        assert p4["doctor_name"] == "Dr. Mona Fathy"
        assert p4["patient_name"] == "Eslam Ashraf"
        assert p4["patient_phone"] == "01012345678"
        assert p4["patient_age"] == 29
        assert p4["patient_location"] == "Nasr City"
        assert p4["visit_type"] == "first_visit"
        assert p4["preferred_day"] == "Sunday"
        assert p4["preferred_date"] == future_date

        # 5) Reschedule allowed >= 2 days before appointment, blocked if < 2 days
        hm = conv_ctrl.action_controller.hospital_model
        all_bookings = await hm.list_bookings(session_id="sess_prog")
        assert len(all_bookings) == 1
        ref = all_bookings[0].booking_reference
        new_future = _next_weekday_iso(1, min_offset=3)
        updated = await hm.update_booking(ref, preferred_day="Tuesday", preferred_date=new_future)
        assert updated.preferred_date == new_future
        assert hm.can_modify_booking(near_date, min_days=2) is False

        # 6) Reschedule enforces the same Doctor Schedule & Mobile Gate (rejects Friday for Sun/Tue doctor & bad phone)
        next_friday = _next_weekday_iso(4, min_offset=3)
        with pytest.raises(ValueError, match="DOCTOR_UNAVAILABLE_DAY"):
            await hm.update_booking(ref, preferred_day="Friday", preferred_date=next_friday)
        with pytest.raises(ValueError, match="INVALID_PHONE"):
            await hm.update_booking(ref, patient_phone="010602011")
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_multi_suggested_specialties_and_unavailable_branch_guard(tmp_path):
    engine, _, _, _, _, _, conv_ctrl = await _setup_test_env(tmp_path)
    try:
        # 1) When medical RAG recommends two specialties (ENT and Pulmonology), booking asks specialty FIRST
        p1, _ = await conv_ctrl.process_message(
            message="I have nasal congestion, sneezing, and cough",
            session_id="sess_multi_spec",
        )
        assert "answer" in p1

        # Simulate multi-specialty slots directly as stored by ConversationController when answer names both
        snap = await conv_ctrl.action_controller.load_directory_snapshot()
        _, slots_after_ent = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_multi_spec",
            snapshot=snap,
            doctor_query=None,
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            slots={"suggested_specialty_codes": ["ent", "pulmonology"]},
            lang="ar",
        )
        p_ask, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_multi_spec",
            snapshot=snap,
            doctor_query=None,
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            slots={"suggested_specialty_codes": ["ent", "pulmonology"]},
            lang="ar",
        )
        assert p_ask["status"] == "needs_clarification"
        assert p_ask["candidates"]["specializations"] == ["الأنف والأذن والحنجرة", "الصدر والجهاز التنفسي"]
        assert p_ask["candidates"]["branches"] == []

        # 2) Explicit branch lacking Pulmonology (New Cairo) returns specialty_unavailable_at_branch instead of empty doctors
        p_unavail, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_multi_spec",
            snapshot=snap,
            doctor_query=None,
            specialty_query="pulmonology",
            branch_query="new_cairo",
            patient_note=None,
            slots=slots_after_ent,
            lang="ar",
        )
        assert p_unavail["status"] == "specialty_unavailable_at_branch"
        assert "القاهرة" in p_unavail["available_in_branches"]
        assert len(p_unavail["branch_specializations"]) > 0
        assert len(p_unavail["alternative_doctors"]) > 0

        # 3) Pivoting out of an earlier suggested specialty (Neurology @ Alexandria) to Internal Medicine -> Dr. Omar Farouk (Cairo) succeeds
        _, _ = await conv_ctrl.process_message(
            message="I have a headache and fever",
            session_id="sess_pivot_clean",
        )
        _, _ = await conv_ctrl.process_message(
            message="Book at the Alexandria branch",
            session_id="sess_pivot_clean",
        )
        p_specs, _ = await conv_ctrl.process_message(
            message="What specializations are available?",
            session_id="sess_pivot_clean",
        )
        assert p_specs["action"] == "list_specializations"

        p_im_docs, _ = await conv_ctrl.process_message(
            message="Who are the Internal Medicine doctors?",
            session_id="sess_pivot_clean",
        )
        assert p_im_docs["action"] == "list_doctors"

        p_omar, _ = await conv_ctrl.process_message(
            message=(
                "Book an appointment with Dr. Omar Farouk at the Cairo branch on Sunday, "
                "Patient Name: Eslam Ashraf, Phone: 01012345678, First Visit"
            ),
            session_id="sess_pivot_clean",
        )
        assert p_omar["status"] == "verified"
        assert p_omar["doctor_name"] == "Dr. Omar Farouk"
        assert p_omar["specialty"] == "Internal Medicine"
        assert p_omar["branch"] == "Cairo"

        # 4) Asking to edit/cancel an existing booking routes to list_bookings (not a fresh book_appointment)
        p_edit_query, meta_edit = await conv_ctrl.process_message(
            message="تمام طب ممكن أعدل في الحجز ولا مش هينفع؟",
            session_id="sess_pivot_clean",
        )
        assert meta_edit["intent"] == IntentType.LIST_BOOKINGS.value
        assert p_edit_query["action"] == "list_bookings"
        assert len(p_edit_query["bookings"]) == 1
        assert p_edit_query["bookings"][0]["booking_reference"] == p_omar["booking_reference"]
        assert "available_days" in p_edit_query["bookings"][0]
        assert p_edit_query["bookings"][0]["can_modify"] is True

        # 5) Asking if a specific doctor exists filters list_doctors to that doctor (not all 26)
        p_doc_omar, meta_omar = await conv_ctrl.process_message(
            message="وعليكم السلام كنت عايز أسأل على الدكتور عمر هل الدكتور عمر موجود؟",
            session_id="sess_doc_filter",
        )
        assert meta_omar["intent"] == IntentType.LIST_DOCTORS.value
        assert p_doc_omar["action"] == "list_doctors"
        assert len(p_doc_omar["doctors"]) == 1
        assert "عمر فاروق" in p_doc_omar["doctors"][0]["name"]

        # 6) Asking about an unlisted doctor returns doctor_not_found instead of all 26 doctors
        p_doc_missing, meta_missing = await conv_ctrl.process_message(
            message="هل الدكتور محمود موجود عندكم؟",
            session_id="sess_doc_filter",
        )
        assert meta_missing["intent"] == IntentType.LIST_DOCTORS.value
        assert p_doc_missing["action"] == "list_doctors"
        assert p_doc_missing["status"] == "doctor_not_found"
        assert p_doc_missing["doctors"] == []

        # 7) Medical query mentioning a specific branch scopes system prompt specs to that branch
        captured_prompts = []
        orig_ans = conv_ctrl.nlp_controller.answer_medical_question

        def _spy_ans(*args, **kwargs):
            captured_prompts.append(kwargs.get("specializations_summary", ""))
            return orig_ans(*args, **kwargs)

        conv_ctrl.nlp_controller.answer_medical_question = _spy_ans
        try:
            await conv_ctrl.process_message(
                message="أنا من سكان الإسكندرية وعندي استقامة في الفقرات العنقية وتنميل في الكتف وضربات قلب سريعة",
                session_id="sess_branch_scope",
            )
            assert captured_prompts
            assert "الإسكندرية" in captured_prompts[-1]
            assert "مصطفى علي" in captured_prompts[-1]
            assert "الأنف والأذن والحنجرة" not in captured_prompts[-1]

            # 8) Unbranched governorate still injects VERIFIED DB doctors (prevents hallucinated names)
            await conv_ctrl.process_message(
                message="أنا من المنوفية وعندي رشح، أروح لأي دكتور؟",
                session_id="sess_monufia",
            )
            assert "رامي سليمان" in captured_prompts[-1]
        finally:
            conv_ctrl.nlp_controller.answer_medical_question = orig_ans

        # 9) Country-level query ("السعودية ... على ما آجي مصر") resolves all KSA branches via DB metadata
        snap = await conv_ctrl.action_controller.load_directory_snapshot()
        ksa_branches = DirectoryMatcher.find_matching_branches("السعودية", snap.branches)
        assert [b.code for b in ksa_branches] == ["riyadh", "jeddah", "dammam"]

        p_ksa, _ = await conv_ctrl.action_controller.list_branches(
            snapshot=snap,
            slots={},
            lang="ar",
            branch_query="السعودية",
        )
        assert p_ksa["action"] == "list_branches"
        assert [b["code"] for b in p_ksa["branches"]] == ["riyadh", "jeddah", "dammam"]

        p_ksa_docs, _ = await conv_ctrl.action_controller.list_doctors(
            snapshot=snap,
            branch_query="السعودية",
            specialty_query="orthopedics",
            slots={},
            lang="ar",
        )
        assert p_ksa_docs["action"] == "list_doctors"
        assert all(d["branch"] in {"الرياض", "جدة", "الدمام"} for d in p_ksa_docs["doctors"])

        p_ksa_book, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_ksa_book",
            snapshot=snap,
            doctor_query=None,
            specialty_query="cardiology",
            branch_query="السعودية",
            patient_note=None,
            slots={},
            lang="ar",
        )
        assert p_ksa_book["status"] == "needs_clarification"
        # Cardiology is offered in Riyadh and Dammam (not Jeddah) -> only valid KSA branches shown
        assert [b["code"] for b in p_ksa_book["candidates"]["branches"]] == [
            "riyadh",
            "dammam",
        ]

        # 10) Geospatial Haversine nearest-branch finder ("الباحة" -> Jeddah closest in KSA, Cairo closest to Monufia in Egypt)
        p_near_baha, baha_slots = await conv_ctrl.action_controller.list_branches(
            snapshot=snap,
            slots={},
            lang="ar",
            wants_nearest=True,
            user_location_query="الباحة",
            user_lat=20.0129,
            user_lon=41.4677,
            user_country="Saudi Arabia",
        )
        assert p_near_baha["status"] == "nearest_branches_found"
        assert p_near_baha["requested_location"] == "الباحة"
        assert p_near_baha["nearest_branch"]["code"] == "jeddah"
        assert "جدة" in p_near_baha["recommendation"]
        # Same-country scoping: never return Egypt branches for a Saudi user
        assert all(b["code"] in {"jeddah", "riyadh", "dammam"} for b in p_near_baha["branches"])
        assert p_near_baha["branches"][0]["code"] == "jeddah"
        assert p_near_baha["branches"][0]["distance_km"] < p_near_baha["branches"][1]["distance_km"]
        assert baha_slots["active_country"] == "Saudi Arabia"

        # 11) When a specialty is unavailable in Jeddah (Internal Medicine), Dammam (same country) ranks first before Egypt
        p_jeddah_im, _ = await conv_ctrl.action_controller.list_doctors(
            snapshot=snap,
            branch_query="jeddah",
            specialty_query="internal_medicine",
            slots={},
            lang="ar",
        )
        assert p_jeddah_im["status"] == "specialty_unavailable_at_branch"
        assert p_jeddah_im["available_in_branches"][0] == "الدمام"

        # 12) Belief state tracking + modular XML prompt + DB-grounded clarifying response
        from unittest.mock import MagicMock

        from stores.llm.LLMEnums import OpenAIEnums

        _, doc_view_slots = await conv_ctrl.action_controller.list_doctors(
            snapshot=snap,
            branch_query="jeddah",
            specialty_query="ent",
            slots={},
            lang="ar",
        )
        assert doc_view_slots["last_viewed_doctor_codes"]

        mock_gen = MagicMock()
        mock_gen.enums = OpenAIEnums
        mock_gen.construct_prompt.side_effect = (
            lambda prompt, role: {"role": role, "content": prompt}
        )
        orig_router_gen = conv_ctrl.intent_router.generation_client
        orig_conv_gen = conv_ctrl.generation_client
        conv_ctrl.intent_router.generation_client = mock_gen
        conv_ctrl.generation_client = mock_gen
        try:
            mock_gen.generate_text.return_value = (
                '{"intent": "greeting_or_other", "doctor_name": "Dr. Majed Al-Subaie"}'
            )
            conv_ctrl.intent_router.route(
                message="يعني تقصد أقرب فرع ومين دكتور ماجد ده؟",
                snapshot=snap,
                slots={
                    "booking_state": "idle",
                    "suggested_doctor_codes": doc_view_slots["last_viewed_doctor_codes"],
                },
                history=[],
            )
            system_msg = mock_gen.generate_text.call_args.kwargs["chat_history"][0]["content"]
            user_msg = mock_gen.generate_text.call_args.kwargs["prompt"]
            assert "<clarify_vs_execute>" in system_msg
            assert "<session_state>" in system_msg
            assert "Dr. Majed Al-Subaie" in system_msg
            assert "<user_message>" in user_msg

            mock_gen.generate_text.return_value = (
                "د. ماجد السبيعي هو استشاري الأنف والأذن والحنجرة في فرع جدة."
            )
            clarify_text = conv_ctrl._handle_greeting_or_recall(
                message="مين دكتور ماجد ده؟",
                lang="ar",
                hospital_name="مجموعة نايل كير الطبية",
                chat_history=[],
                model_id=None,
                snapshot=snap,
            )
            assert "ماجد السبيعي" in clarify_text
            clarify_sys = mock_gen.generate_text.call_args.kwargs["chat_history"][0]["content"]
            assert "<verified_directory>" in clarify_sys
            assert "استشاري" in clarify_sys
            assert "+20 10 2483 9104" in clarify_sys
        finally:
            conv_ctrl.intent_router.generation_client = orig_router_gen
            conv_ctrl.generation_client = orig_conv_gen

        # 13) Explicit doctor selection must NOT fail with verification_mismatch from stale carried branch_code
        p_switch_doc, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_stale_branch",
            snapshot=snap,
            doctor_query="Dr. Omar Farouk",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="إسلام أشرف",
            patient_phone="01012345678",
            visit_type="first_visit",
            preferred_day="Saturday",
            slots={"booking_state": "collecting", "branch_code": "alexandria"},
            lang="ar",
        )
        assert p_switch_doc["status"] == "verified"
        assert "عمر فاروق" in p_switch_doc["doctor_name"]
        assert p_switch_doc["branch"] == "القاهرة"

        # 13B) Deterministic Booking Validation Gate: blocks day-only, unavailable weekday, invalid mobile, past date
        p_day_only, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_gate_checks",
            snapshot=snap,
            doctor_query="Dr. Ahmed El-Masry",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            preferred_day="Saturday",
            slots={"user_location_query": "طوخ، القليوبية"},
            lang="ar",
        )
        assert p_day_only["status"] == "needs_clarification"
        assert set(p_day_only["missing_fields"]) == {"patient_name", "patient_phone", "visit_type"}
        assert p_day_only["resolved_slots"]["preferred_day"] == "Saturday"
        assert p_day_only["resolved_slots"]["patient_location"] == "طوخ، القليوبية"
        assert p_day_only["resolved_slots"]["doctor_id"] is not None
        assert p_day_only["resolved_slots"]["branch_id"] is not None
        assert p_day_only["resolved_slots"]["hospital_id"] is not None

        # 13C) Last-Turn Sticky Language Fallback: numeric-only follow-up in an Arabic session stays 'ar'
        _, m_ar1 = await conv_ctrl.process_message(
            message="السلام عليكم",
            session_id="sess_sticky_lang",
        )
        assert m_ar1["language"] == "ar"
        _, m_num_ar = await conv_ctrl.process_message(
            message="01012345678",
            session_id="sess_sticky_lang",
        )
        assert m_num_ar["language"] == "ar"
        # Switching to English updates last-turn language, so subsequent numeric turn inherits 'en'
        _, m_en2 = await conv_ctrl.process_message(
            message="Hello",
            session_id="sess_sticky_lang",
        )
        assert m_en2["language"] == "en"
        _, m_num_en = await conv_ctrl.process_message(
            message="2027-01-10",
            session_id="sess_sticky_lang",
        )
        assert m_num_en["language"] == "en"

        p_bad_day_phone, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_gate_checks",
            snapshot=snap,
            doctor_query="Dr. Ahmed El-Masry",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="أحمد علي",
            patient_phone="021561606516",
            visit_type="first_visit",
            preferred_day="Friday",
            preferred_date="2020-01-03",
            slots={},
            lang="ar",
        )
        assert p_bad_day_phone["status"] == "needs_clarification"
        assert "patient_phone" in p_bad_day_phone["missing_fields"]
        assert "preferred_day" in p_bad_day_phone["missing_fields"]
        assert "preferred_date" in p_bad_day_phone["missing_fields"]
        assert len(p_bad_day_phone["validation_errors"]) >= 3

        # 14) Global geo-resolution on medical_question (El-Marg -> Cairo + New Cairo ONLY, NO Alexandria)
        #     and persisting nearest_branch_code for seamless recommendation/booking follow-up
        captured_geo_prompts = []
        orig_ans_geo = conv_ctrl.nlp_controller.answer_medical_question

        def _spy_geo_ans(*args, **kwargs):
            captured_geo_prompts.append(
                (kwargs.get("branches_summary", ""), kwargs.get("specializations_summary", ""))
            )
            return orig_ans_geo(*args, **kwargs)

        orig_r_gen = conv_ctrl.intent_router.generation_client
        orig_c_gen = conv_ctrl.generation_client
        orig_n_gen = conv_ctrl.nlp_controller.generation_client
        geo_mock_gen = MagicMock()
        geo_mock_gen.enums = OpenAIEnums
        geo_mock_gen.process_text.side_effect = lambda t: (t or "")[:4000]
        geo_mock_gen.construct_prompt.side_effect = (
            lambda prompt, role: {"role": role, "content": prompt}
        )
        conv_ctrl.nlp_controller.answer_medical_question = _spy_geo_ans
        conv_ctrl.intent_router.generation_client = geo_mock_gen
        conv_ctrl.generation_client = geo_mock_gen
        conv_ctrl.nlp_controller.generation_client = geo_mock_gen
        try:
            geo_mock_gen.generate_text.side_effect = [
                json.dumps(
                    {
                        "intent": "medical_question",
                        "branch": None,
                        "wants_nearest": False,
                        "user_location_query": "المرج",
                        "user_lat": 30.1525,
                        "user_lon": 31.3396,
                        "user_country": "Egypt",
                        "standalone_query": "ألم في البطن وحموضة",
                    },
                    ensure_ascii=False,
                ),
                "يُنصح بمراجعة عيادة الباطنة العامة في أقرب فرع لك بالقاهرة مثل د. عمر فاروق.",
                json.dumps(
                    {
                        "intent": "book_appointment",
                        "branch": None,
                        "specialty": "internal_medicine",
                        "doctor_name": None,
                        "wants_nearest": False,
                        "standalone_query": "حجز موعد وترشيح طبيب",
                    },
                    ensure_ascii=False,
                ),
            ]
            _, meta_marg = await conv_ctrl.process_message(
                message="أنا قاعد في المرج وعندي حموضة ووجع في بطني",
                session_id="sess_marg_geo",
            )
            assert meta_marg["intent"] == "medical_question"
            assert captured_geo_prompts
            b_sum, s_sum = captured_geo_prompts[-1]
            assert "القاهرة" in s_sum
            assert "الإسكندرية" not in s_sum
            assert "الرياض" not in s_sum
            assert "الأقرب" in b_sum

            # Turn 2: Booking request without restating Cairo auto-scopes to Cairo via nearest_branch_code
            p_marg_book, _ = await conv_ctrl.process_message(
                message="طيب عايز أحجز مع دكتور رشحلي حد",
                session_id="sess_marg_geo",
            )
            assert p_marg_book["action"] == "book_appointment"
            assert p_marg_book["status"] == "needs_clarification"
            assert p_marg_book["candidates"]["doctors"]
            assert all(d["branch"] == "القاهرة" for d in p_marg_book["candidates"]["doctors"])
        finally:
            conv_ctrl.nlp_controller.answer_medical_question = orig_ans_geo
            conv_ctrl.nlp_controller.generation_client = orig_n_gen
            conv_ctrl.intent_router.generation_client = orig_r_gen
            conv_ctrl.generation_client = orig_c_gen

        # 15) Pediatrics clinical age gate + Arabic-Indic mobile digits + CST Saudi prefix
        p_peds_adult, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_peds_age",
            snapshot=snap,
            doctor_query="Dr. Yasmin Adel",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="محمود كمال",
            patient_phone="٠١٠١٢٣٤٥٦٧٨",
            patient_age=70,
            visit_type="first_visit",
            preferred_day="Sunday",
            slots={},
            lang="ar",
        )
        assert p_peds_adult["status"] == "needs_clarification"
        assert "patient_age" in p_peds_adult["missing_fields"]
        assert "patient_phone" not in p_peds_adult["missing_fields"]
        assert p_peds_adult["resolved_slots"]["patient_phone"] == "01012345678"
        assert any("18" in err for err in p_peds_adult["validation_errors"])

        # Invalid Saudi prefix (052...) rejected while valid CST (055...) + Pediatrics child age (6) passes
        p_bad_ksa, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_peds_age",
            snapshot=snap,
            doctor_query="Dr. Yasmin Adel",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="محمود كمال",
            patient_phone="0521234567",
            patient_age=6,
            visit_type="first_visit",
            preferred_day="Sunday",
            slots={},
            lang="ar",
        )
        assert p_bad_ksa["status"] == "needs_clarification"
        assert "patient_phone" in p_bad_ksa["missing_fields"]

        p_peds_child, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_peds_ok",
            snapshot=snap,
            doctor_query="Dr. Yasmin Adel",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="محمود كمال",
            patient_phone="٠٥٥١٢٣٤٥٦٧",
            patient_age=6,
            visit_type="first_visit",
            preferred_day="Sunday",
            slots={},
            lang="ar",
        )
        assert p_peds_child["status"] == "verified"
        assert p_peds_child["patient_phone"] == "0551234567"
        assert p_peds_child["patient_age"] == 6

        # 16) Strict multi-tenant isolation on bookings (list, update, cancel)
        from datetime import date, timedelta

        def _next_day_iso(target_weekday: int, min_days_ahead: int = 3) -> str:
            d = date.today() + timedelta(days=min_days_ahead)
            while d.weekday() != target_weekday:
                d += timedelta(days=1)
            return d.isoformat()

        hosp_model = conv_ctrl.action_controller.hospital_model
        await conv_ctrl.session_model.get_or_create_session(
            "sess_tenant_alpha", tenant_id="usr_alpha", channel_type="web"
        )
        await conv_ctrl.session_model.get_or_create_session(
            "sess_tenant_beta", tenant_id="usr_beta", channel_type="web"
        )
        future_sun = _next_day_iso(6, min_days_ahead=3)
        p_alpha, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_tenant_alpha",
            tenant_id="usr_alpha",
            snapshot=snap,
            doctor_query="Dr. Ahmed El-Masry",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="Alpha Patient",
            patient_phone="01011112222",
            visit_type="first_visit",
            preferred_day="Saturday",
            preferred_date=_next_day_iso(5, min_days_ahead=3),
            slots={},
            lang="en",
        )
        p_beta, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_tenant_beta",
            tenant_id="usr_beta",
            snapshot=snap,
            doctor_query="Dr. Yasmin Adel",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="Beta Child",
            patient_phone="01122223333",
            patient_age=7,
            visit_type="first_visit",
            preferred_day="Sunday",
            preferred_date=future_sun,
            slots={},
            lang="en",
        )
        alpha_ref = p_alpha["booking_reference"]
        beta_ref = p_beta["booking_reference"]

        alpha_list = await hosp_model.list_bookings(tenant_id="usr_alpha")
        beta_list = await hosp_model.list_bookings(tenant_id="usr_beta")
        assert [b.booking_reference for b in alpha_list] == [alpha_ref]
        assert [b.booking_reference for b in beta_list] == [beta_ref]

        # Deleting a chat session must NOT erase the tenant's booking, and in-chat list_bookings stays isolated
        assert await conv_ctrl.session_model.delete_session("sess_tenant_alpha", tenant_id="usr_alpha")
        in_chat_alpha, _ = await conv_ctrl.action_controller.list_bookings(
            session_id="sess_fresh_alpha",
            snapshot=snap,
            slots={},
            lang="en",
            tenant_id="usr_alpha",
        )
        assert [b["booking_reference"] for b in in_chat_alpha["bookings"]] == [alpha_ref]

        # Session rename is strictly tenant-scoped
        renamed_beta = await conv_ctrl.session_model.rename_session(
            "sess_tenant_beta", "Pediatrics Checkup", tenant_id="usr_beta"
        )
        assert renamed_beta is not None and renamed_beta.title == "Pediatrics Checkup"
        assert (
            await conv_ctrl.session_model.rename_session(
                "sess_tenant_beta", "Hijacked Title", tenant_id="usr_alpha"
            )
            is None
        )

        # Cross-tenant update & cancel must return None (blocked)
        assert (
            await hosp_model.update_booking(
                booking_reference=beta_ref,
                patient_phone="01099998888",
                tenant_id="usr_alpha",
            )
            is None
        )
        assert (
            await hosp_model.cancel_booking(
                booking_reference=beta_ref,
                tenant_id="usr_alpha",
            )
            is None
        )
        # Same-tenant update with Arabic digits succeeds
        updated_beta = await hosp_model.update_booking(
            booking_reference=beta_ref,
            patient_phone="٠١٢٣٤٥٦٧٨٩٠",
            tenant_id="usr_beta",
        )
        assert updated_beta is not None
        assert updated_beta.patient_phone == "01234567890"

        # 17) Lightweight PIN-protected WorkspaceAccount (2-word name uniqueness + PBKDF2 PIN check)
        from models.WorkspaceModel import WorkspaceModel

        ws_model = WorkspaceModel(session_factory=hosp_model.session_factory)
        acc = await ws_model.register_account(
            full_name="مروة فوزي",
            pin="١٢٣٤",
            tenant_id="usr_marwa",
            phone="01012345678",
        )
        assert acc.tenant_id == "usr_marwa"
        assert acc.pin_hash != "1234" and "$" in acc.pin_hash

        # Duplicate name (even with Teh-Marbuta/Heh variant) must be rejected
        with pytest.raises(ValueError, match="NAME_TAKEN"):
            await ws_model.register_account(
                full_name="مروه فوزى",
                pin="9999",
                tenant_id="usr_other",
            )

        # Wrong PIN rejected; right PIN returns exact tenant_id; change_pin enforces current PIN
        assert await ws_model.authenticate_account("مروة فوزي", "0000") is None
        authed = await ws_model.authenticate_account("مروة فوزي", "1234")
        assert authed is not None and authed.tenant_id == "usr_marwa"
        with pytest.raises(ValueError, match="WRONG_CURRENT_PIN"):
            await ws_model.change_pin("usr_marwa", "9999", "5678")
        assert await ws_model.change_pin("usr_marwa", "1234", "٥٦٧٨") is not None
        assert await ws_model.authenticate_account("مروة فوزي", "1234") is None
        assert await ws_model.authenticate_account("مروة فوزي", "5678") is not None

        # 18) Out-of-network country (Dubai, UAE) explicitly states no branch in UAE + recommends closest international branch
        p_dubai, _ = await conv_ctrl.action_controller.list_branches(
            snapshot=snap,
            slots={},
            lang="ar",
            wants_nearest=True,
            user_location_query="دبي",
            user_lat=25.2048,
            user_lon=55.2708,
            user_country="UAE",
        )
        assert p_dubai["no_branch_in_country"] is True
        assert "لا يوجد لدينا فرع" in p_dubai["recommendation"]
        assert p_dubai["nearest_branch"]["code"] == "dammam"

        # 19) Patient slots (name/age) reset cleanly after booking + duplicate booking prevented idempotently
        p_father, slots_after_father = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_family_dup",
            tenant_id="usr_family",
            snapshot=snap,
            doctor_query="Dr. Ahmed El-Masry",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="كمال محمود",
            patient_phone="01033334444",
            patient_age=65,
            visit_type="first_visit",
            preferred_day="Saturday",
            preferred_date=_next_day_iso(5, min_days_ahead=4),
            slots={},
            lang="ar",
        )
        assert p_father["status"] == "verified"
        assert "patient_age" not in slots_after_father
        assert "patient_name" not in slots_after_father

        # Submitting exact same booking again returns existing booking_reference without duplicating DB row
        p_father_dup, _ = await conv_ctrl.action_controller.book_appointment(
            session_id="sess_family_dup",
            tenant_id="usr_family",
            snapshot=snap,
            doctor_query="Dr. Ahmed El-Masry",
            specialty_query=None,
            branch_query=None,
            patient_note=None,
            patient_name="كمال محمود",
            patient_phone="01033334444",
            patient_age=65,
            visit_type="first_visit",
            preferred_day="Saturday",
            preferred_date=_next_day_iso(5, min_days_ahead=4),
            slots={},
            lang="ar",
        )
        assert p_father_dup["status"] == "verified"
        assert p_father_dup.get("duplicate_prevented") is True
        assert p_father_dup["booking_reference"] == p_father["booking_reference"]
        fam_rows = await hosp_model.list_bookings(tenant_id="usr_family")
        assert len(fam_rows) == 1
    finally:
        await engine.dispose()
