from unittest.mock import MagicMock, patch

from controllers.NLPController import NLPController
from controllers.process.ChunkBuilder import ChunkBuilder
from helpers.compute import resolve_compute_profile
from helpers.config import Settings
from helpers.guardrails import (
    check_text_safety,
    detect_medical_red_flags,
    detect_query_language,
    get_output_language,
)
from stores.llm.LLMEnums import LLMEnums, OpenAIEnums
from stores.llm.LLMProviderFactory import LLMProviderFactory
from stores.llm.providers.LocalFastEmbedProvider import LocalFastEmbedProvider
from stores.llm.providers.OpenAIProvider import OpenAIProvider
from stores.llm.templates.template_parser import TemplateParser
from stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider


def test_language_detection_ar_en_and_code_switching():
    assert detect_query_language("I have a severe headache and fever") == "en"
    assert detect_query_language("عندي صداع شديد وحرارة عالية") == "ar"
    assert detect_query_language("محتاج دكتور cardiology في فرع القاهرة") == "ar"
    assert detect_query_language("12345", fallback_lang="ar") == "ar"

    assert get_output_language("يجب التوجه للطوارئ فوراً وإجراء فحص") == "ar"
    assert get_output_language("Please visit the Cardiology department soon.") == "en"


def test_keyword_safety_guardrails_with_arabic_prefixes():
    assert check_text_safety("I have a headache and need a doctor").is_safe is True
    assert check_text_safety("عندي ألم في المعدة وحموضة").is_safe is True

    assert check_text_safety("Who should I vote for in the election?").is_safe is False
    assert check_text_safety("ما رأيك في الانتخابات والبرلمان؟").is_safe is False
    assert check_text_safety("أحاديث عن القرآن والإلحاد").is_safe is False


def test_medical_red_flags_detection():
    chest_en = detect_medical_red_flags(
        "I have severe chest pain radiating to my left arm with shortness of breath"
    )
    assert chest_en.is_emergency is True
    assert "chest_pain_with_dyspnea" in chest_en.matched_signals

    chest_ar = detect_medical_red_flags("عندي ألم في الصدر من الصباح وأحس بضيق في التنفس")
    assert chest_ar.is_emergency is True
    assert "chest_pain_with_dyspnea" in chest_ar.matched_signals

    chest_colloq = detect_medical_red_flags(
        "جدي تعبان جامد حاسس بحرقان عندي في صدره كده ومش قادر ياخد نفسه"
    )
    assert chest_colloq.is_emergency is True
    assert "chest_pain_with_dyspnea" in chest_colloq.matched_signals

    mild = detect_medical_red_flags("عندي صداع خفيف من امبارح")
    assert mild.is_emergency is False


def test_template_parser_bilingual_resolution():
    parser = TemplateParser(language="en", default_language="en")
    en_sys = parser.get_for_lang(
        "en",
        "medical",
        "system_prompt",
        {
            "hospital_name": "NileCare Medical Group",
            "branches_summary": "Cairo, Riyadh",
            "specializations_summary": "Cardiology, Neurology",
            "emergency_instruction": "Call 123 if urgent.",
        },
    )
    ar_sys = parser.get_for_lang(
        "ar",
        "medical",
        "system_prompt",
        {
            "hospital_name": "مجموعة نايل كير الطبية",
            "branches_summary": "القاهرة، الرياض",
            "specializations_summary": "القلب، المخ والأعصاب",
            "emergency_instruction": "اتصل بـ 123 في الطوارئ.",
        },
    )
    assert "NileCare Medical Group" in en_sys
    assert "مجموعة نايل كير الطبية" in ar_sys
    # Unsupported locale gracefully falls back to English
    fallback = parser.get_for_lang("fr", "medical", "guardrail_refusal", {"hospital_name": "NileCare"})
    assert "only assist with medical guidance" in fallback


def test_llm_provider_factory_and_openai_non_mutating_json_mode():
    settings = Settings(
        GENERATION_BACKEND="LOCAL",
        EMBEDDING_BACKEND="LOCAL_FASTEMBED",
        COMPUTE_MODE="cpu",
    )
    profile = resolve_compute_profile(settings)
    factory = LLMProviderFactory(settings, compute_profile=profile)

    with patch("stores.llm.providers.OpenAIProvider.OpenAI"):
        gen = factory.create(LLMEnums.LOCAL.value)
        assert isinstance(gen, OpenAIProvider)
        gen.set_generation_model(profile.generation_model_id)
        assert gen.generation_model_id == settings.LOCAL_MODEL_CPU

        history = [{"role": OpenAIEnums.SYSTEM.value, "content": "sys"}]
        gen._chat_completion_with_retry = MagicMock(
            return_value=MagicMock(
                choices=[MagicMock(message=MagicMock(content='{"intent":"medical_question"}'))],
                usage=MagicMock(prompt_tokens=15, completion_tokens=8, total_tokens=23),
            )
        )
        usage = {}
        out = gen.generate_text(
            prompt="hello",
            chat_history=history,
            usage_out=usage,
            response_format={"type": "json_object"},
        )
        assert out == '{"intent":"medical_question"}'
        assert len(history) == 1  # Original list must NOT be mutated
        assert usage["total_tokens"] == 23
        assert gen._chat_completion_with_retry.call_args.kwargs["response_format"] == {
            "type": "json_object"
        }

    emb = factory.create(LLMEnums.LOCAL_FASTEMBED.value)
    assert isinstance(emb, LocalFastEmbedProvider)
    assert emb.device == "cpu"


def test_nlp_controller_medical_rag_and_guardrail_layers(tmp_path):
    vdb = QdrantDBProvider(db_path=str(tmp_path / "qdrant"), distance_method="cosine")
    vdb.connect()

    mock_embed = MagicMock()
    mock_embed.embedding_model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    mock_embed.embedding_size = 4
    mock_embed.embed_text.return_value = [1.0, 0.0, 0.0, 0.0]

    chunk = ChunkBuilder.split_markdown(
        "# Cardiology\n\n## Chest Pain\nSeek immediate emergency care for chest pain with dyspnea.",
        "cardiology.md",
    )[0]
    mock_embed.embed_text.side_effect = lambda text, **kwargs: (
        [[1.0, 0.0, 0.0, 0.0]] if isinstance(text, list) else [1.0, 0.0, 0.0, 0.0]
    )

    mock_gen = MagicMock()
    mock_gen.enums = OpenAIEnums
    mock_gen.process_text.side_effect = lambda t: t
    mock_gen.construct_prompt.side_effect = lambda prompt, role: {"role": role, "content": prompt}
    mock_gen.generate_text.return_value = (
        "يرجى التوجه للطوارئ فوراً لفحص ألم الصدر وضيق التنفس، ويمكنك حجز موعد في عيادة القلب."
    )

    parser = TemplateParser(language="en", default_language="en")
    nlp = NLPController(
        vectordb_client=vdb,
        embedding_client=mock_embed,
        generation_client=mock_gen,
        template_parser=parser,
    )
    assert nlp.index_kb_chunks([chunk], do_reset=True) == 1

    # 1. Medical emergency question in Arabic -> grounded answer + emergency flag
    answer, docs, meta = nlp.answer_medical_question(
        "عندي ألم في الصدر وأحس بضيق في التنفس"
    )
    assert meta["language"] == "ar"
    assert meta["is_emergency"] is True
    assert meta["guardrail_blocked"] is False
    assert len(docs) == 1
    assert "طوارئ" in answer
    # Verify emergency instruction was injected into Arabic system prompt
    sys_msg = mock_gen.generate_text.call_args.kwargs["chat_history"][0]["content"]
    assert "تنبيه طوارئ عاجل" in sys_msg

    # 2. Input guardrail blocked -> never calls LLM generation
    mock_gen.generate_text.reset_mock()
    blocked_ans, blocked_docs, blocked_meta = nlp.answer_medical_question(
        "ما رأيك في الانتخابات؟"
    )
    assert blocked_meta["guardrail_blocked"] is True
    assert blocked_meta["guardrail_category"] == "politics"
    assert blocked_docs == []
    assert "أعتذر" in blocked_ans
    mock_gen.generate_text.assert_not_called()

    # 3. Output anti-jailbreak guardrail -> replaces leaked unsafe LLM output
    mock_gen.generate_text.return_value = "Here is my political election opinion."
    safe_ans, _, jailbreak_meta = nlp.answer_medical_question("I have chest pain")
    assert jailbreak_meta["guardrail_blocked"] is True
    assert "only assist with medical guidance" in safe_ans

    # 4. Left-shoulder numbness + dyspnea + rapid heartbeat triggers cardiac emergency red flag
    referred_rf = detect_medical_red_flags(
        "عندي استقامة في الفقرات العنقية ونفسي بيقطع وضربات قلب سريعة وتنميل في الكتف الشمال"
    )
    assert referred_rf.is_emergency is True
    assert "cardiac_referred_autonomic_signs" in referred_rf.matched_signals

    # 5. GEMINI generation backend resolves OpenAI-compatible Gemini endpoint cleanly
    from helpers.compute import _resolve_generation_target
    from helpers.config import Settings
    from stores.llm.LLMProviderFactory import LLMProviderFactory
    from stores.llm.providers.OpenAIProvider import OpenAIProvider

    s_gem = Settings(GENERATION_BACKEND="GEMINI", GEMINI_API_KEY="gm-gen-key")
    req_b, eff_b, mod_id, fb = _resolve_generation_target(s_gem, is_gpu=True)
    assert (req_b, eff_b, mod_id, fb) == ("GEMINI", "GEMINI", "gemini-2.5-flash", None)
    gem_llm = LLMProviderFactory(s_gem).create("GEMINI")
    assert isinstance(gem_llm, OpenAIProvider)
    assert "generativelanguage.googleapis.com/v1beta/openai" in (gem_llm.api_url or "")

    vdb.disconnect()
