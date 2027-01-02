from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIStatusError, AuthenticationError, BadRequestError, RateLimitError

from controllers.NLPController import NLPController
from helpers.config import Settings
from scripts import seed_and_index
from stores.llm.LLMEnums import CoHereEnums, OpenAIEnums
from stores.llm.providers.AzureProvider import AzureProvider
from stores.llm.providers.CoHereProvider import ApiError, CoHereProvider
from stores.llm.providers.LocalFastEmbedProvider import infer_embedding_size
from stores.llm.providers.OpenAIProvider import OpenAIProvider
from stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider


def _make_httpx_response(status_code: int, body: dict | None = None) -> httpx.Response:
    req = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    return httpx.Response(status_code=status_code, json=body or {"error": "err"}, request=req)


def test_openai_provider_openrouter_headers_max_retries_and_fallbacks():
    with patch("stores.llm.providers.OpenAIProvider.OpenAI") as mock_openai_cls:
        provider = OpenAIProvider(
            api_key="or-key",
            api_url="https://openrouter.ai/api/v1",
        )
        provider.set_generation_model("openai/gpt-4o-mini")

        init_kwargs = mock_openai_cls.call_args.kwargs
        assert init_kwargs["max_retries"] == 0
        assert init_kwargs["base_url"] == "https://openrouter.ai/api/v1"
        assert "X-Title" in init_kwargs["default_headers"]

        resp_400 = _make_httpx_response(400, {"error": "response_format unsupported"})
        ok_resp = MagicMock(
            choices=[MagicMock(message=MagicMock(content='{"intent":"medical_question"}'))],
            usage=MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        provider.client.chat.completions.create.side_effect = [
            BadRequestError("unsupported", response=resp_400, body=None),
            ok_resp,
        ]
        out = provider.generate_text(
            prompt="hello",
            response_format={"type": "json_object"},
        )
        assert out == '{"intent":"medical_question"}'
        assert provider.client.chat.completions.create.call_count == 2
        second_kwargs = provider.client.chat.completions.create.call_args_list[1].kwargs
        assert "response_format" not in second_kwargs

        provider.client.chat.completions.create.reset_mock()
        resp_401 = _make_httpx_response(401, {"error": "bad key"})
        provider.client.chat.completions.create.side_effect = AuthenticationError(
            "unauthorized", response=resp_401, body=None
        )
        with pytest.raises(AuthenticationError):
            provider.generate_text(prompt="hello")
        assert provider.client.chat.completions.create.call_count == 1

        provider.client.chat.completions.create.reset_mock()
        resp_429 = _make_httpx_response(429, {"error": "rate limit"})
        provider.client.chat.completions.create.side_effect = [
            RateLimitError("slow down", response=resp_429, body=None),
            ok_resp,
        ]
        with patch("tenacity.nap.time.sleep"):
            assert provider.generate_text(prompt="hello") == '{"intent":"medical_question"}'
        assert provider.client.chat.completions.create.call_count == 2


def test_cohere_provider_preamble_request_options_response_format_and_retries():
    with patch("stores.llm.providers.CoHereProvider.cohere.Client") as mock_cohere_cls:
        provider = CoHereProvider(api_key="co-key")
        provider.set_generation_model("command-r-plus")
        provider.set_embedding_model("embed-multilingual-v3.0", 1024)

        assert "timeout" in mock_cohere_cls.call_args.kwargs

        ok_chat = MagicMock(
            text='{"intent":"list_branches"}',
            meta=MagicMock(tokens=MagicMock(input_tokens=20, output_tokens=7)),
        )
        provider.client.chat.return_value = ok_chat

        history = [
            {"role": CoHereEnums.SYSTEM.value, "message": "System rules here"},
            {"role": CoHereEnums.USER.value, "message": "Hi"},
            {"role": CoHereEnums.ASSISTANT.value, "message": "Hello!"},
        ]
        usage = {}
        out = provider.generate_text(
            prompt="What branches do you have?",
            chat_history=history,
            usage_out=usage,
            response_format={"type": "json_object"},
        )
        assert out == '{"intent":"list_branches"}'
        assert usage == {"prompt_tokens": 20, "completion_tokens": 7, "total_tokens": 27}
        assert len(history) == 3  # caller list must not be mutated

        call_kwargs = provider.client.chat.call_args.kwargs
        assert call_kwargs["preamble"] == "System rules here"
        assert call_kwargs["chat_history"] == [
            {"role": "USER", "message": "Hi"},
            {"role": "CHATBOT", "message": "Hello!"},
        ]
        assert call_kwargs["response_format"] == {"type": "json_object"}
        assert call_kwargs["request_options"]["max_retries"] == 0

        # 400 fallback drops response_format cleanly
        err_400 = ApiError(status_code=400, body="response_format invalid")
        provider.client.chat.reset_mock()
        provider.client.chat.side_effect = [err_400, ok_chat]
        out2 = provider.generate_text(
            prompt="test",
            chat_history=[{"role": OpenAIEnums.SYSTEM.value, "content": "sys"}],
            response_format={"type": "json_object"},
        )
        assert out2 == '{"intent":"list_branches"}'
        assert provider.client.chat.call_count == 2
        assert "response_format" not in provider.client.chat.call_args_list[1].kwargs

        # 401 fails fast without tenacity sleep
        provider.client.chat.reset_mock()
        provider.client.chat.side_effect = ApiError(status_code=401, body="unauthorized")
        with pytest.raises(ApiError):
            provider.generate_text(prompt="test")
        assert provider.client.chat.call_count == 1

        # Embed passes request_options max_retries=0
        provider.client.embed.return_value = MagicMock(
            embeddings=MagicMock(float=[[0.1, 0.2]])
        )
        vec = provider.embed_text("fever", document_type="query")
        assert vec == [0.1, 0.2]
        assert provider.client.embed.call_args.kwargs["request_options"]["max_retries"] == 0


def test_azure_provider_disables_sdk_retries_and_bad_request_fallback():
    az_settings = Settings(AZURE_AUTH_MODE="api_key")
    with (
        patch("stores.llm.providers.AzureProvider.get_settings", return_value=az_settings),
        patch("stores.llm.providers.AzureProvider.AzureOpenAI") as mock_azure_cls,
    ):
        provider = AzureProvider(
            endpoint="https://example.openai.azure.com/",
            api_version="2024-12-01-preview",
            api_key="az-key",
        )
        provider.set_generation_model("gpt-4o-mini")
        assert mock_azure_cls.call_args.kwargs["max_retries"] == 0

        resp_400 = _make_httpx_response(400, {"error": "json unsupported"})
        ok_resp = MagicMock(
            choices=[MagicMock(message=MagicMock(content="ok"))],
            usage=None,
        )
        provider.client.chat.completions.create.side_effect = [
            APIStatusError("bad request", response=resp_400, body=None),
            ok_resp,
        ]
        assert provider.generate_text(prompt="hi", response_format={"type": "json_object"}) == "ok"
        assert provider.client.chat.completions.create.call_count == 2
        assert "response_format" not in provider.client.chat.completions.create.call_args_list[1].kwargs


def test_infer_embedding_size_cloud_and_local_models():
    assert infer_embedding_size("openai/text-embedding-3-small") == 1536
    assert infer_embedding_size("openai/text-embedding-3-large") == 3072
    assert infer_embedding_size("embed-multilingual-v3.0") == 1024
    assert infer_embedding_size("qwen/qwen3-embedding-8b") == 4096
    assert infer_embedding_size("BAAI/bge-m3") == 1024
    assert infer_embedding_size("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == 384


def test_qdrant_dimension_mismatch_guard_and_nlp_safe_search(tmp_path):
    vdb = QdrantDBProvider(db_path=str(tmp_path / "qdrant"), distance_method="cosine")
    vdb.connect()
    try:
        vdb.create_collection("medical_knowledge_base", embedding_size=4, do_reset=True)
        assert vdb.get_collection_vector_size("medical_knowledge_base") == 4

        with pytest.raises(ValueError, match="vector size=4"):
            vdb.create_collection("medical_knowledge_base", embedding_size=8, do_reset=False)

        mock_embed = MagicMock()
        mock_embed.embedding_model_id = "new-8d-model"
        mock_embed.embed_text.return_value = [0.1] * 8
        nlp = NLPController(vectordb_client=vdb, embedding_client=mock_embed)
        assert nlp.search_medical_kb("headache") == []

        assert vdb.create_collection("medical_knowledge_base", embedding_size=8, do_reset=True) is True
        assert vdb.get_collection_vector_size("medical_knowledge_base") == 8
    finally:
        vdb.disconnect()


@pytest.mark.asyncio
async def test_seed_and_index_uses_factory_for_configured_embedding_backend(tmp_path):
    db_file = tmp_path / "seed_test.db"
    qdrant_dir = tmp_path / "qdrant"
    test_settings = Settings(
        DATABASE_URL=f"sqlite+aiosqlite:///{db_file.as_posix()}",
        VECTOR_DB_PATH=str(qdrant_dir),
        EMBEDDING_BACKEND="COHERE",
        EMBEDDING_MODEL_ID="embed-multilingual-v3.0",
        EMBEDDING_MODEL_SIZE=1024,
        COHERE_API_KEY="dummy-cohere-key",
    )

    mock_embed_client = MagicMock()
    mock_embed_client.embedding_model_id = "embed-multilingual-v3.0"
    mock_embed_client.embedding_size = 1024
    mock_embed_client.embed_text.side_effect = lambda text, **kwargs: (
        [[0.25] * 8 for _ in text] if isinstance(text, list) else [0.25] * 8
    )

    mock_factory_instance = MagicMock()
    mock_factory_instance.create.return_value = mock_embed_client

    with (
        patch.object(seed_and_index, "get_settings", return_value=test_settings),
        patch.object(
            seed_and_index, "LLMProviderFactory", return_value=mock_factory_instance
        ) as mock_factory_cls,
    ):
        await seed_and_index.run_seed_and_index(do_reset_vectors=True)

    mock_factory_cls.assert_called_once()
    mock_factory_instance.create.assert_called_once_with("COHERE")
    mock_embed_client.set_embedding_model.assert_called_once_with(
        model_id="embed-multilingual-v3.0",
        embedding_size=1024,
    )


def test_isolated_per_provider_switching_and_local_fallback(caplog):
    from helpers.compute import resolve_compute_profile
    from stores.llm.LLMProviderFactory import LLMProviderFactory

    with patch("helpers.compute._detect_cuda_available", return_value=True):
        # 1) Switching only GENERATION_BACKEND="OPENROUTER" picks OpenRouter config & model
        s_or = Settings(
            GENERATION_BACKEND="OPENROUTER",
            OPENROUTER_API_KEY="sk-or-test",
            OPENROUTER_MODEL_ID="openai/gpt-4o-mini",
            LOCAL_MODEL_GPU="qwen2.5:7b",
            COHERE_API_KEY="co-test",
            COHERE_MODEL_ID="command-r-plus",
        )
        p_or = resolve_compute_profile(s_or)
        assert p_or.requested_generation_backend == "OPENROUTER"
        assert p_or.effective_generation_backend == "OPENROUTER"
        assert p_or.generation_model_id == "openai/gpt-4o-mini"
        assert p_or.generation_fallback_reason is None

        with patch("stores.llm.providers.OpenAIProvider.OpenAI") as mock_oa:
            client = LLMProviderFactory(s_or, compute_profile=p_or).create(
                p_or.effective_generation_backend
            )
            assert client is not None
            assert mock_oa.call_args.kwargs["base_url"] == "https://openrouter.ai/api/v1"
            assert mock_oa.call_args.kwargs["api_key"] == "sk-or-test"

        # 2) Switching only GENERATION_BACKEND="COHERE" picks Cohere model without touching LOCAL
        s_co = s_or.model_copy(update={"GENERATION_BACKEND": "COHERE"})
        p_co = resolve_compute_profile(s_co)
        assert p_co.effective_generation_backend == "COHERE"
        assert p_co.generation_model_id == "command-r-plus"

        # 3) Missing key logs ERROR and cleanly falls back to LOCAL when ALLOW_LOCAL_FALLBACK=True
        caplog.clear()
        s_missing = Settings(
            GENERATION_BACKEND="OPENROUTER",
            OPENROUTER_API_KEY="",
            ALLOW_LOCAL_FALLBACK=True,
        )
        p_fb = resolve_compute_profile(s_missing)
        assert p_fb.requested_generation_backend == "OPENROUTER"
        assert p_fb.effective_generation_backend == "LOCAL"
        assert p_fb.generation_model_id == s_missing.LOCAL_MODEL_GPU
        assert p_fb.generation_fallback_reason is not None
        assert "OPENROUTER_API_KEY" in p_fb.generation_fallback_reason
        assert any(rec.levelname == "ERROR" for rec in caplog.records)

        # 4) Explicit local model override via LOCAL_MODEL_ID (e.g., gemma3:4b) + OLLAMA alias work
        s_gemma = Settings(GENERATION_BACKEND="OLLAMA", LOCAL_MODEL_ID="gemma3:4b")
        p_gemma = resolve_compute_profile(s_gemma)
        assert p_gemma.effective_generation_backend == "LOCAL"
        assert p_gemma.generation_model_id == "gemma3:4b"

        # 5) Strict mode (ALLOW_LOCAL_FALLBACK=False) raises ValueError on missing credentials
        s_strict = Settings(
            GENERATION_BACKEND="COHERE",
            COHERE_API_KEY="",
            ALLOW_LOCAL_FALLBACK=False,
        )
        with pytest.raises(ValueError, match="COHERE_API_KEY"):
            resolve_compute_profile(s_strict)


def test_intent_router_zero_regex_primary_and_offline_fallback_guards():
    from types import SimpleNamespace

    from controllers.IntentRouter import IntentRouter
    from helpers.entity_matcher import DirectorySnapshot
    from stores.llm.LLMEnums import OpenAIEnums

    snapshot = DirectorySnapshot(
        hospital=SimpleNamespace(id=1, code="NILE", name_en="NileCare", name_ar="نايل كير"),
        branches=[
            SimpleNamespace(
                id=1,
                code="cairo",
                name_en="Cairo",
                name_ar="القاهرة",
                city_en="Cairo",
                city_ar="القاهرة",
                aliases_json=[],
            )
        ],
        specializations=[
            SimpleNamespace(
                id=1, code="cardiology", name_en="Cardiology", name_ar="القلب", aliases_json=[]
            )
        ],
        doctors=[],
    )

    mock_gen = MagicMock()
    mock_gen.enums = OpenAIEnums
    mock_gen.construct_prompt.side_effect = lambda prompt, role: {"role": role, "content": prompt}

    router = IntentRouter(generation_client=mock_gen)

    # 1) Primary LLM path (Zero-Regex NLU): OOV phrases extracted by LLM pass through cleanly
    mock_gen.generate_text.return_value = '{"intent":"list_specializations","branch":"Dubai"}'
    r1 = router.route("What specializations are available at the Dubai branch?", snapshot)
    assert r1.branch_query == "Dubai"

    mock_gen.generate_text.return_value = (
        '{"intent":"book_appointment","branch":"cairo","doctor_name":"Dr. Strange"}'
    )
    r2 = router.route("I want to book an appointment with Dr. Strange in Cairo", snapshot)
    assert r2.doctor_query == "Dr. Strange"
    assert r2.branch_query == "cairo"

    mock_gen.generate_text.return_value = (
        '{"intent":"list_doctors","branch":"cairo","specialty":"طب الأسنان"}'
    )
    r3 = router.route("عندكم دكاترة طب الأسنان في القاهرة؟", snapshot)
    assert r3.specialty_query == "طب الأسنان"
    assert r3.branch_query == "cairo"

    # 2) Zero-Regex online LLM prevents colloquial demonstratives ("الدكتور هذا منيح") regex hijack
    mock_gen.generate_text.return_value = (
        '{"intent":"book_appointment","doctor_name":null,"branch":null}'
    )
    r_colloq = router.route(
        "طالما انت شايف ان الدكتور هذا منيح مافيش مشكلة احجزلي معاه", snapshot
    )
    assert r_colloq.doctor_query is None

    # 3) Offline fallback (generation_client=None) recovers OOV without hijacking demonstratives
    offline_router = IntentRouter(generation_client=None)
    assert (
        offline_router.route(
            "What specializations are available at the Dubai branch?", snapshot
        ).branch_query
        == "Dubai"
    )
    assert (
        offline_router.route(
            "I want to book an appointment with Dr. Strange in Cairo", snapshot
        ).doctor_query
        == "Dr. Strange"
    )
    assert (
        offline_router.route("عندكم دكاترة طب الأسنان في القاهرة؟", snapshot).specialty_query
        == "طب الأسنان"
    )
    assert (
        offline_router.route(
            "طالما انت شايف ان الدكتور هذا منيح مافيش مشكلة احجزلي معاه", snapshot
        ).doctor_query
        is None
    )


def test_nlp_controller_handles_llm_exception_gracefully_without_http_500(tmp_path):
    from controllers.process.ChunkBuilder import ChunkBuilder
    from stores.llm.templates.template_parser import TemplateParser

    vdb = QdrantDBProvider(db_path=str(tmp_path / "qdrant"), distance_method="cosine")
    vdb.connect()
    try:
        mock_embed = MagicMock()
        mock_embed.embedding_model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        mock_embed.embedding_size = 4
        mock_embed.embed_text.side_effect = lambda text, **kwargs: (
            [[1.0, 0.0, 0.0, 0.0]] if isinstance(text, list) else [1.0, 0.0, 0.0, 0.0]
        )

        chunk = ChunkBuilder.split_markdown("# Neurology\n\n## Headache\nRest and hydrate.", "neuro.md")[0]
        mock_gen = MagicMock()
        mock_gen.enums = OpenAIEnums
        mock_gen.process_text.side_effect = lambda t: t
        mock_gen.construct_prompt.side_effect = lambda prompt, role: {"role": role, "content": prompt}
        mock_gen.generate_text.side_effect = RuntimeError("OpenRouter 402 insufficient credits")

        nlp = NLPController(
            vectordb_client=vdb,
            embedding_client=mock_embed,
            generation_client=mock_gen,
            template_parser=TemplateParser(language="en", default_language="en"),
        )
        nlp.index_kb_chunks([chunk], do_reset=True)
        answer, docs, meta = nlp.answer_medical_question("I have a severe headache")
        assert "temporarily unavailable" in answer.lower()
        assert len(docs) == 1
        assert "OpenRouter 402" in meta["llm_error"]
    finally:
        vdb.disconnect()


def test_isolated_embedding_backend_switching_and_arabic_fallback_boundaries():
    from types import SimpleNamespace

    from controllers.IntentRouter import IntentRouter, IntentType
    from helpers.compute import resolve_compute_profile
    from helpers.entity_matcher import DirectorySnapshot

    with patch("helpers.compute._detect_cuda_available", return_value=False):
        s_or_emb = Settings(
            EMBEDDING_BACKEND="OPENROUTER",
            OPENROUTER_API_KEY="sk-or-test",
            OPENROUTER_EMBEDDING_MODEL_ID="openai/text-embedding-3-small",
        )
        p_or = resolve_compute_profile(s_or_emb)
        assert p_or.effective_embedding_backend == "OPENROUTER"
        assert p_or.embedding_model_id == "openai/text-embedding-3-small"
        assert p_or.embedding_model_size == 1536
        assert p_or.embedding_fallback_reason is None

        s_co_emb = Settings(
            EMBEDDING_BACKEND="COHERE",
            COHERE_API_KEY="co-test",
        )
        p_co = resolve_compute_profile(s_co_emb)
        assert p_co.effective_embedding_backend == "COHERE"
        assert p_co.embedding_model_id == "embed-multilingual-v3.0"
        assert p_co.embedding_model_size == 1024

        s_missing_emb = Settings(EMBEDDING_BACKEND="COHERE", COHERE_API_KEY="", ALLOW_LOCAL_FALLBACK=True)
        p_fb = resolve_compute_profile(s_missing_emb)
        assert p_fb.effective_embedding_backend == "LOCAL_FASTEMBED"
        assert p_fb.embedding_model_size == 384
        assert p_fb.embedding_fallback_reason is not None

    # Arabic fallback word boundaries: 'المستشفى' / 'المتاحة' must NOT match pain ('الم')
    snap = DirectorySnapshot(
        hospital=None,
        branches=[
            SimpleNamespace(
                id=1,
                code="new_cairo",
                name_en="New Cairo",
                name_ar="القاهرة الجديدة",
                city_en="New Cairo",
                city_ar="القاهرة الجديدة",
                aliases_json=[],
            )
        ],
        specializations=[],
        doctors=[],
    )
    router = IntentRouter(generation_client=None)
    assert router.route("إيه فروع المستشفى المتاحة وعناوينها؟", snap).intent == IntentType.LIST_BRANCHES
    assert router.route("إيه التخصصات المتاحة في فرع القاهرة الجديدة؟", snap).intent == IntentType.LIST_SPECIALIZATIONS
    assert router.route("عندي الم في الصدر من الصباح", snap).intent == IntentType.MEDICAL_QUESTION


def test_qdrant_local_reindex_across_different_dimensions_succeeds(tmp_path):
    vdb = QdrantDBProvider(db_path=str(tmp_path / "qdrant"), distance_method="cosine")
    vdb.connect()
    try:
        assert vdb.create_collection("medical_knowledge_base", embedding_size=384, do_reset=True)
        assert vdb.insert_many("medical_knowledge_base", ["doc1"], [[0.1] * 384]) is True
        vdb.disconnect()

        vdb2 = QdrantDBProvider(db_path=str(tmp_path / "qdrant"), distance_method="cosine")
        vdb2.connect()
        assert vdb2.get_collection_vector_size("medical_knowledge_base") == 384
        assert vdb2.create_collection("medical_knowledge_base", embedding_size=1536, do_reset=True)
        assert vdb2.get_collection_vector_size("medical_knowledge_base") == 1536
        assert vdb2.insert_many("medical_knowledge_base", ["doc2"], [[0.2] * 1536]) is True
        hits = vdb2.search_by_vector("medical_knowledge_base", [0.2] * 1536, limit=1)
        assert len(hits) == 1
        assert hits[0].text == "doc2"
        vdb2.disconnect()
    finally:
        vdb.disconnect()


def test_nlp_handles_embedding_exception_gracefully_and_fallback_location_beats_clinics():
    from controllers.IntentRouter import IntentRouter, IntentType
    from helpers.entity_matcher import DirectorySnapshot
    from stores.llm.templates.template_parser import TemplateParser

    mock_vdb = MagicMock()
    mock_embed = MagicMock()
    mock_embed.embedding_model_id = "openai/text-embedding-3-small"
    mock_embed.embed_text.side_effect = RuntimeError("Error code: 402 - Insufficient credits")

    nlp = NLPController(
        vectordb_client=mock_vdb,
        embedding_client=mock_embed,
        generation_client=MagicMock(),
        template_parser=TemplateParser(language="en", default_language="en"),
    )
    ans, docs, meta = nlp.answer_medical_question("severe headache")
    assert "temporarily unavailable" in ans.lower()
    assert docs == []
    assert "Insufficient credits" in meta["embedding_error"]

    router = IntentRouter(generation_client=None)
    snap = DirectorySnapshot(hospital=None, branches=[], specializations=[], doctors=[])
    assert router.route("Where are your hospital clinics located?", snap).intent == IntentType.LIST_BRANCHES


@pytest.mark.asyncio
async def test_list_specializations_rejects_unlisted_specialty_without_hallucination():
    from types import SimpleNamespace

    from controllers.HospitalActionController import HospitalActionController
    from helpers.entity_matcher import DirectorySnapshot

    snapshot = DirectorySnapshot(
        hospital=SimpleNamespace(id=1, code="NILE", name_en="NileCare", name_ar="نايل كير"),
        branches=[
            SimpleNamespace(
                id=1,
                code="cairo",
                name_en="Cairo",
                name_ar="القاهرة",
                city_en="Cairo",
                city_ar="القاهرة",
                aliases_json=[],
            )
        ],
        specializations=[
            SimpleNamespace(id=1, code="cardiology", name_en="Cardiology", name_ar="القلب", aliases_json=[])
        ],
        doctors=[],
    )
    mock_hospital_model = MagicMock()
    mock_hospital_model.list_specializations = AsyncMock(
        return_value=[
            SimpleNamespace(id=1, code="cardiology", name_en="Cardiology", name_ar="القلب", aliases_json=[])
        ]
    )
    action = HospitalActionController(hospital_model=mock_hospital_model)
    payload, _ = await action.list_specializations(
        snapshot=snapshot,
        branch_query="cairo",
        specialty_query="طب الأسنان",
        slots={},
        lang="ar",
    )
    assert payload["action"] == "list_specializations"
    assert payload["status"] == "specialty_not_found"
    assert payload["requested_specialty"] == "طب الأسنان"
    assert payload["requested_branch"] == "القاهرة"
    assert payload["branch_specializations"] == ["القلب"]


@pytest.mark.asyncio
async def test_list_doctors_handles_specialty_unavailable_at_branch_and_unknown_specialty():
    from types import SimpleNamespace

    from controllers.HospitalActionController import HospitalActionController
    from helpers.entity_matcher import DirectorySnapshot

    riyadh = SimpleNamespace(
        id=2,
        code="riyadh",
        name_en="Riyadh",
        name_ar="الرياض",
        city_en="Riyadh",
        city_ar="الرياض",
        aliases_json=[],
    )
    cairo = SimpleNamespace(
        id=1,
        code="cairo",
        name_en="Cairo",
        name_ar="القاهرة",
        city_en="Cairo",
        city_ar="القاهرة",
        aliases_json=[],
    )
    cardio = SimpleNamespace(id=1, code="cardiology", name_en="Cardiology", name_ar="القلب", aliases_json=[])
    ortho = SimpleNamespace(id=2, code="orthopedics", name_en="Orthopedics", name_ar="العظام", aliases_json=[])
    alt_doc = SimpleNamespace(
        id=10,
        code="doc-ortho-1",
        name_en="Dr. Tariq",
        name_ar="د. طارق",
        specialization=ortho,
        branch=cairo,
        available_days="Sun-Wed",
        aliases_json=[],
    )
    snapshot = DirectorySnapshot(
        hospital=SimpleNamespace(id=1, code="NILE", name_en="NileCare", name_ar="نايل كير"),
        branches=[cairo, riyadh],
        specializations=[cardio, ortho],
        doctors=[alt_doc],
    )

    mock_model = MagicMock()
    mock_model.list_specializations = AsyncMock(return_value=[cardio])
    mock_model.list_doctors = AsyncMock(side_effect=[[], [alt_doc]])

    action = HospitalActionController(hospital_model=mock_model)
    payload, _ = await action.list_doctors(
        snapshot=snapshot,
        branch_query="riyadh",
        specialty_query="orthopedics",
        slots={},
        lang="en",
    )
    assert payload["action"] == "list_doctors"
    assert payload["doctors"] == []
    assert payload["status"] == "specialty_unavailable_at_branch"
    assert payload["available_in_branches"] == ["Cairo"]
    assert len(payload["alternative_doctors"]) == 1
    assert payload["alternative_doctors"][0]["name"] == "Dr. Tariq"
    assert payload["branch_specializations"] == ["Cardiology"]

    payload_err, _ = await action.list_doctors(
        snapshot=snapshot,
        branch_query="riyadh",
        specialty_query="dentistry",
        slots={},
        lang="en",
    )
    assert payload_err["action"] == "list_doctors"
    assert payload_err["status"] == "specialty_not_found"
    assert payload_err["requested_branch"] == "Riyadh"
    assert payload_err["branch_specializations"] == ["Cardiology"]


def test_chunk_builder_separates_bilingual_kb_into_pure_language_chunks():
    import re

    from controllers.process.ChunkBuilder import ChunkBuilder

    kb_dir = Path(__file__).resolve().parents[2] / "data" / "medical_kb"
    all_chunks = []
    for md_file in sorted(kb_dir.glob("*.md")):
        all_chunks.extend(
            ChunkBuilder.split_markdown(md_file.read_text(encoding="utf-8"), md_file.name)
        )

    en_chunks = [c for c in all_chunks if c.metadata.get("lang") == "en"]
    ar_chunks = [c for c in all_chunks if c.metadata.get("lang") == "ar"]
    assert len(en_chunks) >= 14
    assert len(ar_chunks) >= 14
    assert len(en_chunks) + len(ar_chunks) == len(all_chunks)

    ar_script = re.compile(r"[\u0600-\u06FF]")
    latin_word = re.compile(r"[A-Za-z]{4,}")
    for chunk in en_chunks:
        assert not ar_script.search(chunk.text), f"Arabic leaked into EN chunk: {chunk.text[:80]}"
        assert "|" not in chunk.metadata["section"]
    for chunk in ar_chunks:
        assert ar_script.search(chunk.text), f"Missing Arabic in AR chunk: {chunk.text[:80]}"
        assert not latin_word.search(chunk.text), f"English prose leaked into AR chunk: {chunk.text[:80]}"
        assert "|" not in chunk.metadata["section"]

    single_lang = ChunkBuilder.split_markdown("# Cardiology\n\n## Chest Pain\nSeek care.", "mono.md")
    assert len(single_lang) == 1
    assert single_lang[0].metadata["lang"] == "en"


def test_qdrant_and_nlp_language_filtered_search_isolates_ar_and_en(tmp_path):
    from controllers.process.ChunkBuilder import KBChunk

    vdb = QdrantDBProvider(db_path=str(tmp_path / "qdrant_lang"), distance_method="cosine")
    vdb.connect()
    try:
        mock_embed = MagicMock()
        mock_embed.embedding_model_id = "mock-embed"

        # Return nearly identical vectors for EN & AR docs so metadata.lang filter determines hit!
        def fake_embed_text(text, **kwargs):
            if isinstance(text, list):
                return [[0.9, 0.1, 0.0, 0.0] if "ألم" in t else [1.0, 0.0, 0.0, 0.0] for t in text]
            return [1.0, 0.0, 0.0, 0.0]

        mock_embed.embed_text.side_effect = fake_embed_text

        nlp = NLPController(vectordb_client=vdb, embedding_client=mock_embed)
        chunks = [
            KBChunk(text="[Cardiology]\nChest pain emergency", metadata={"source": "c.md", "lang": "en"}),
            KBChunk(text="[أمراض القلب]\nألم الصدر يستدعي الطوارئ", metadata={"source": "c.md", "lang": "ar"}),
        ]
        assert nlp.index_kb_chunks(chunks, collection_name="kb_lang_test", do_reset=True) == 2

        ar_hits = nlp.search_medical_kb("ألم في الصدر", limit=2, collection_name="kb_lang_test", score_threshold=0.5)
        assert len(ar_hits) == 1
        assert ar_hits[0].metadata["lang"] == "ar"

        en_hits = nlp.search_medical_kb("chest pain", limit=2, collection_name="kb_lang_test", score_threshold=0.5)
        assert len(en_hits) == 1
        assert en_hits[0].metadata["lang"] == "en"
    finally:
        vdb.disconnect()


def test_router_sanitizes_string_null_and_overrides_hallucinated_doctor():
    from types import SimpleNamespace

    from controllers.IntentRouter import IntentRouter
    from helpers.entity_matcher import DirectorySnapshot

    parsed = IntentRouter._parse_router_json(
        '{"intent": "list_specializations", "doctor_name": "null", "specialty": "None", "branch": "new_cairo", "patient_note": "N/A"}'
    )
    assert parsed is not None
    assert parsed.doctor_name is None
    assert parsed.specialty is None
    assert parsed.branch == "new_cairo"
    assert parsed.patient_note is None

    cairo = SimpleNamespace(
        id=1, code="cairo", name_en="Cairo", name_ar="القاهرة", city_en="Cairo", city_ar="القاهرة", aliases_json=[]
    )
    cardio = SimpleNamespace(id=1, code="cardiology", name_en="Cardiology", name_ar="القلب", aliases_json=[])
    internal = SimpleNamespace(id=5, code="internal", name_en="Internal Medicine", name_ar="الباطنة", aliases_json=[])
    ahmed = SimpleNamespace(
        id=3,
        code="doc_ahmed",
        name_en="Dr. Ahmed El-Masry",
        name_ar="د. أحمد المصري",
        specialization=cardio,
        branch=cairo,
        aliases_json=[],
    )
    omar = SimpleNamespace(
        id=7,
        code="doc_omar",
        name_en="Dr. Omar Farouk",
        name_ar="د. عمر فاروق",
        specialization=internal,
        branch=cairo,
        aliases_json=[],
    )
    snap = DirectorySnapshot(
        hospital=SimpleNamespace(id=1, code="DMS", name_en="Hospital", name_ar="مستشفى"),
        branches=[cairo],
        specializations=[cardio, internal],
        doctors=[ahmed, omar],
    )

    mock_gen = MagicMock()
    mock_gen.enums.SYSTEM.value = "system"
    mock_gen.construct_prompt.side_effect = lambda prompt, role: {"role": role, "content": prompt}
    # Stale carried-over specialty/branch leaked by LLM alongside an explicit doctor switch are stripped
    mock_gen.generate_text.return_value = (
        '{"intent": "book_appointment", "doctor_name": "د. عمر فاروق", "specialty": "Cardiology", "branch": "Cairo"}'
    )

    router = IntentRouter(generation_client=mock_gen)
    res = router.route("طيب احجزلي كمان موعد مع دكتور عمر فاروق", snap)
    assert res.doctor_query == "Dr. Omar Farouk"
    assert res.specialty_query is None
    assert res.branch_query is None

    # Zero-Keyword-Override: negating Alexandria ("اللي هيوديني إسكندرية؟") must NOT hijack LLM branch=null
    alex = SimpleNamespace(
        id=2,
        code="alexandria",
        name_en="Alexandria",
        name_ar="الإسكندرية",
        city_en="Alexandria",
        city_ar="الإسكندرية",
        aliases_json=["إسكندرية", "اسكندرية"],
    )
    snap_with_alex = DirectorySnapshot(
        hospital=snap.hospital,
        branches=[cairo, alex],
        specializations=[cardio, internal],
        doctors=[ahmed, omar],
    )
    mock_gen.generate_text.return_value = (
        '{"intent": "book_appointment", "doctor_name": "Dr. Omar Farouk", "specialty": null, "branch": null}'
    )
    res_neg = router.route(
        "لا خليني في الاقرب بقى، خليني مع دكتور عمر فاروق. لأن أنا في المرج اللي هيوديني إسكندرية؟",
        snap_with_alex,
    )
    assert res_neg.doctor_query == "Dr. Omar Farouk"
    assert res_neg.branch_query is None

    # Zero-Regex primary NLU preserves LLM-extracted OOV specialty ("طب الأسنان") cleanly
    derm = SimpleNamespace(
        id=4, code="dermatology", name_en="Dermatology", name_ar="الأمراض الجلدية", aliases_json=[]
    )
    snap_with_derm = DirectorySnapshot(
        hospital=snap.hospital,
        branches=[cairo],
        specializations=[cardio, derm, internal],
        doctors=[ahmed, omar],
    )
    mock_gen.generate_text.return_value = (
        '{"intent": "list_doctors", "specialty": "طب الأسنان", "branch": "cairo"}'
    )
    res_dental = router.route("عندكم دكاترة طب الأسنان في القاهرة؟", snap_with_derm)
    assert res_dental.specialty_query == "طب الأسنان"
    assert res_dental.branch_query == "cairo"

    # Coreference resolution: LLM resolves "احجزلي معاه" to Arabic DB name -> canonicalized to name_en
    mock_gen.generate_text.return_value = (
        '{"intent": "book_appointment", "doctor_name": "د. أحمد المصري", "specialty": null, "branch": null}'
    )
    res_coref = router.route(
        "طالما انت شايف ان الدكتور هذا منيح مافيش مشكلة احجزلي معاه", snap_with_derm
    )
    assert res_coref.doctor_query == "Dr. Ahmed El-Masry"

    # Two-phase grounding: LLM extracts OOV city ("طنطا") -> list_branches rejects it cleanly instead of listing all branches
    mock_gen.generate_text.return_value = (
        '{"intent": "list_branches", "branch": "طنطا", "specialty": null, "doctor_name": null}'
    )
    res_city = router.route("هل ليكم مكان أو عيادة في طنطا؟", snap_with_derm)
    assert res_city.branch_query == "طنطا"

    # Guardrails against LLM copying full sentence, putting branch name inside specialty, or guessing cairo for all-branches
    mock_gen.generate_text.return_value = (
        '{"intent": "list_branches", "branch": "cairo", "specialty": null, "doctor_name": null}'
    )
    res_all_b = router.route("إيه فروع المستشفى المتاحة وعناوينها؟", snap_with_derm)
    assert res_all_b.branch_query is None

    mock_gen.generate_text.return_value = (
        '{"intent": "list_branches", "branch": "Where are your hospital clinics located?", "specialty": null}'
    )
    res_sent_b = router.route("Where are your hospital clinics located?", snap_with_derm)
    assert res_sent_b.branch_query is None

    mock_gen.generate_text.return_value = (
        '{"intent": "list_specializations", "branch": "cairo", "specialty": "Cairo"}'
    )
    res_branch_in_spec = router.route("What specializations are available at the Cairo branch?", snap_with_derm)
    assert res_branch_in_spec.branch_query == "cairo"
    assert res_branch_in_spec.specialty_query is None


@pytest.mark.asyncio
async def test_list_branches_validates_requested_branch_query():
    from types import SimpleNamespace

    from controllers.HospitalActionController import HospitalActionController
    from helpers.entity_matcher import DirectorySnapshot

    alex = SimpleNamespace(
        id=2,
        code="alexandria",
        name_en="Alexandria",
        name_ar="الإسكندرية",
        city_en="Alexandria",
        city_ar="الإسكندرية",
        address_en="Smouha, Alex",
        address_ar="سموحة، الإسكندرية",
        phone="123",
        aliases_json=["smouha", "سموحة"],
    )
    snapshot = DirectorySnapshot(
        hospital=SimpleNamespace(id=1, code="NILE", name_en="NileCare", name_ar="نايل كير"),
        branches=[alex],
        specializations=[],
        doctors=[],
    )
    action = HospitalActionController(hospital_model=MagicMock())

    missing_payload, _ = await action.list_branches(
        snapshot=snapshot, slots={}, lang="ar", branch_query="طنطا"
    )
    assert missing_payload["action"] == "list_branches"
    assert missing_payload["status"] == "branch_not_found"
    assert missing_payload["requested_branch"] == "طنطا"
    assert missing_payload["available_branches"] == ["الإسكندرية"]

    matched_payload, slots_out = await action.list_branches(
        snapshot=snapshot, slots={}, lang="en", branch_query="smouha"
    )
    assert matched_payload["action"] == "list_branches"
    assert matched_payload["branch"] == "Alexandria"
    assert len(matched_payload["branches"]) == 1
    assert slots_out["last_viewed_branch"] == "alexandria"
