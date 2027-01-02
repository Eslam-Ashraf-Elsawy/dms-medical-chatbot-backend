import io
import os
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import UploadFile
from httpx import ASGITransport, AsyncClient

from controllers.VoiceController import VoiceController, build_domain_stt_prompt
from helpers.compute import resolve_compute_profile
from helpers.config import Settings, get_settings
from helpers.entity_matcher import DirectorySnapshot
from helpers.exceptions import AudioValidationError, TranscriptionError
from main import create_app
from stores.stt.providers.FasterWhisperProvider import FasterWhisperProvider
from stores.stt.providers.OpenAIWhisperProvider import OpenAIWhisperProvider
from stores.stt.STTInterface import (
    TranscriptionResult,
    normalize_language_hint,
    resolve_detected_language,
)
from stores.stt.STTProviderFactory import STTProviderFactory


def _make_wav_bytes(duration_sec: float = 0.25, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * int(duration_sec * sample_rate))
    return buf.getvalue()


def test_whisper_language_hint_normalization_and_missing_pkg(tmp_path):
    assert normalize_language_hint(None) is None
    assert normalize_language_hint("auto") is None
    assert normalize_language_hint("string") is None
    assert normalize_language_hint("ar-EG") == "ar"
    assert normalize_language_hint("en_US") == "en"

    with patch("stores.stt.providers.FasterWhisperProvider.importlib.util.find_spec", return_value=None):
        assert FasterWhisperProvider.is_package_installed() is False
        factory = STTProviderFactory(Settings(MODEL_CACHE_DIR=str(tmp_path)))
        assert factory.create("FASTER_WHISPER") is None


def test_faster_whisper_provider_cuda_fallback_and_runtime_resilience(tmp_path):
    mock_seg = SimpleNamespace(text=" عندي ألم في الصدر ")
    mock_info = SimpleNamespace(language="ar", language_probability=0.97, duration=2.45)

    created_calls = []

    class FakeWhisperModel:
        def __init__(self, model_id, device="cpu", compute_type="int8", download_root=None):
            created_calls.append((model_id, device, compute_type, download_root))
            if device == "cuda":
                raise RuntimeError("Library cudnn64_9.dll is not found")

        def transcribe(self, path, **kwargs):
            assert os.path.exists(path)
            return [mock_seg], mock_info

    fake_mod = SimpleNamespace(WhisperModel=FakeWhisperModel)
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(_make_wav_bytes())

    created_calls.clear()
    with patch.dict(sys.modules, {"faster_whisper": fake_mod}):
        with patch(
            "stores.stt.providers.FasterWhisperProvider._can_ctranslate2_use_cuda",
            return_value=True,
        ):
            provider = FasterWhisperProvider(
                model_id="large-v3-turbo",
                cpu_fallback_model_id="small",
                device="cuda",
                compute_type="float16",
                cache_dir=str(tmp_path / "models"),
            )
            out = provider.transcribe_file(str(audio_file), language="ar-EG")

    assert created_calls[0][:3] == ("large-v3-turbo", "cuda", "float16")
    assert created_calls[1][:3] == ("small", "cpu", "int8")
    assert out.text == "عندي ألم في الصدر"
    assert out.language == "ar"
    assert out.device == "cpu"
    assert out.compute_type == "int8"
    assert out.model_id == "small"
    assert out.duration_seconds == 2.45


def test_faster_whisper_provider_late_cuda_runtime_error_falls_back_to_cpu(tmp_path):
    audio_file = tmp_path / "sample.wav"
    audio_file.write_bytes(_make_wav_bytes())

    class FakeLateFailModel:
        def __init__(self, model_id, device="cpu", compute_type="int8", download_root=None):
            self.device = device

        def transcribe(self, path, **kwargs):
            if self.device == "cuda":
                raise RuntimeError("CUDA out of memory")
            return [SimpleNamespace(text="severe headache")], SimpleNamespace(
                language="en", language_probability=0.99, duration=1.5
            )

    with patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=FakeLateFailModel)}):
        with patch(
            "stores.stt.providers.FasterWhisperProvider._can_ctranslate2_use_cuda",
            return_value=True,
        ):
            provider = FasterWhisperProvider(
                model_id="small",
                cpu_fallback_model_id="small",
                device="cuda",
                compute_type="float16",
                cache_dir=str(tmp_path),
            )
            res = provider.transcribe_file(str(audio_file))

    assert res.text == "severe headache"
    assert res.device == "cpu"
    assert res.compute_type == "int8"


@pytest.mark.asyncio
async def test_voice_controller_validation_and_temp_cleanup():
    mock_stt = MagicMock()
    mock_stt.is_available.return_value = True
    vc = VoiceController(stt_client=mock_stt)

    bad_ext = UploadFile(filename="malware.exe", file=io.BytesIO(b"123"))
    with pytest.raises(AudioValidationError) as exc_ext:
        await vc.transcribe_upload(bad_ext)
    assert exc_ext.value.status_code == 400

    empty_file = UploadFile(filename="empty.wav", file=io.BytesIO(b""))
    with pytest.raises(AudioValidationError) as exc_empty:
        await vc.transcribe_upload(empty_file)
    assert exc_empty.value.status_code == 400

    # Oversized rejection checks MAX_AUDIO_SIZE_MB cleanly
    vc.app_settings = Settings(MAX_AUDIO_SIZE_MB=1)
    too_big = UploadFile(filename="big.wav", file=io.BytesIO(b"0" * (1024 * 1024 + 50)))
    with pytest.raises(AudioValidationError) as exc_big:
        await vc.transcribe_upload(too_big)
    assert exc_big.value.status_code == 413

    # Silent / empty transcript yields clean 422 TranscriptionError and deletes temp path
    vc.app_settings = Settings(MAX_AUDIO_SIZE_MB=25)
    seen_paths = []

    def fake_silent(path, lang=None, initial_prompt=None):
        seen_paths.append(path)
        assert os.path.exists(path)
        return TranscriptionResult(
            text="   ",
            language="en",
            language_probability=0.5,
            duration_seconds=0.3,
            model_id="small",
            device="cpu",
            compute_type="int8",
        )

    mock_stt.transcribe_file.side_effect = fake_silent
    valid_wav = UploadFile(filename="note.wav", file=io.BytesIO(_make_wav_bytes()))
    with pytest.raises(TranscriptionError) as exc_silent:
        await vc.transcribe_upload(valid_wav)
    assert exc_silent.value.status_code == 422
    assert len(seen_paths) == 1
    assert not os.path.exists(seen_paths[0])


@pytest.mark.asyncio
async def test_voice_endpoints_transcribe_and_e2e_chat_voice(tmp_path, monkeypatch):
    db_file = tmp_path / "voice_api.db"
    qdrant_dir = tmp_path / "qdrant_voice"
    monkeypatch.setenv("DATABASE_URL", f"sqlite+aiosqlite:///{db_file.as_posix()}")
    monkeypatch.setenv("VECTOR_DB_PATH", str(qdrant_dir))
    monkeypatch.setenv("COMPUTE_MODE", "cpu")
    monkeypatch.setenv("BOOKING_REQUIRE_PATIENT_DETAILS", "true")
    get_settings.cache_clear()

    mock_stt = MagicMock()
    mock_stt.is_available.return_value = True
    mock_stt.transcribe_file.return_value = TranscriptionResult(
        text="احجز موعد مع دكتور أحمد المصري في القاهرة",
        language="ar",
        language_probability=0.98,
        duration_seconds=3.1,
        model_id="small",
        device="cpu",
        compute_type="int8",
    )

    with patch("helpers.compute._detect_cuda_available", return_value=False):
        profile = resolve_compute_profile(Settings(COMPUTE_MODE="cpu", MODEL_CACHE_DIR=str(tmp_path)))

    app = create_app()
    try:
        async with app.router.lifespan_context(app):
            # Swap STT & IntentRouter LLM cleanly for isolated deterministic HTTP test
            app.state.stt_client = mock_stt
            app.state.voice_controller = VoiceController(stt_client=mock_stt)
            app.state.intent_router.generation_client = None
            app.state.compute_profile = profile

            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                # 1) /voice/transcribe matches PDF contract ("text_transcribed")
                r_trans = await client.post(
                    "/api/v1/voice/transcribe",
                    files={"file": ("patient_ar.wav", _make_wav_bytes(), "audio/wav")},
                )
                assert r_trans.status_code == 200
                dt = r_trans.json()
                assert dt["text_transcribed"] == "احجز موعد مع دكتور أحمد المصري في القاهرة"
                assert dt["language"] == "ar"
                assert dt["model"] == "small"

                # 2) /chat/voice transcribes & executes ConversationController booking cleanly
                r_chat = await client.post(
                    "/api/v1/chat/voice",
                    files={"file": ("booking_ar.wav", _make_wav_bytes(), "audio/wav")},
                    data={"session_id": "voice-test-sess-1"},
                )
                assert r_chat.status_code == 200
                assert r_chat.headers.get("x-response-type") == "action"
                assert r_chat.headers.get("x-intent") == "book_appointment"
                assert r_chat.headers.get("x-language") == "ar"
                dc = r_chat.json()
                assert dc["text_transcribed"] == "احجز موعد مع دكتور أحمد المصري في القاهرة"
                assert dc["chat_response"]["action"] == "book_appointment"
                assert dc["chat_response"]["status"] == "needs_clarification"
                assert dc["chat_response"]["resolved_slots"]["doctor_name"] == "د. أحمد المصري"
                assert "patient_name" in dc["chat_response"]["missing_fields"]
                assert "patient_phone" in dc["chat_response"]["missing_fields"]
                assert "visit_type" in dc["chat_response"]["missing_fields"]

                # 3) Missing faster-whisper returns 503 cleanly instead of 500
                app.state.voice_controller = VoiceController(stt_client=None)
                r_503 = await client.post(
                    "/api/v1/voice/transcribe",
                    files={"file": ("audio.wav", _make_wav_bytes(), "audio/wav")},
                )
                assert r_503.status_code == 503
    finally:
        get_settings.cache_clear()


def test_stt_factory_cloud_openai_groq_and_fallback(tmp_path, caplog):
    import httpx
    from openai import BadRequestError

    # 1) GROQ backend resolves Groq base URL & whisper-large-v3 cleanly
    with patch("stores.stt.providers.OpenAIWhisperProvider.OpenAI") as mock_oa:
        s_groq = Settings(
            STT_BACKEND="GROQ",
            OPENAI_STT_API_KEY="gsk-test-123",
            MODEL_CACHE_DIR=str(tmp_path),
        )
        stt = STTProviderFactory(s_groq).create()
        assert isinstance(stt, OpenAIWhisperProvider)
        assert stt.model_id == "whisper-large-v3"
        assert mock_oa.call_args.kwargs["base_url"] == "https://api.groq.com/openai/v1"
        assert mock_oa.call_args.kwargs["max_retries"] == 0

    # 2) Missing cloud key with ALLOW_LOCAL_FALLBACK=True logs ERROR and returns local FasterWhisperProvider
    caplog.clear()
    s_fb = Settings(
        STT_BACKEND="OPENAI",
        OPENAI_STT_API_KEY="",
        OPENAI_API_KEY="",
        ALLOW_LOCAL_FALLBACK=True,
        MODEL_CACHE_DIR=str(tmp_path),
    )
    stt_fb = STTProviderFactory(s_fb).create()
    assert isinstance(stt_fb, FasterWhisperProvider)
    assert any(rec.levelname == "ERROR" for rec in caplog.records)

    # 3) OpenAIWhisperProvider handles verbose_json -> 400 BadRequest fallback to json cleanly
    audio_file = tmp_path / "cloud_test.wav"
    audio_file.write_bytes(_make_wav_bytes())

    req = httpx.Request("POST", "https://api.openai.com/v1/audio/transcriptions")
    bad_req = BadRequestError(
        "response_format verbose_json unsupported",
        response=httpx.Response(400, json={"error": "bad_request"}, request=req),
        body={"error": "bad_request"},
    )
    ok_resp = SimpleNamespace(text="عندي صداع مستمر", language="arabic", duration=2.2)

    with patch("stores.stt.providers.OpenAIWhisperProvider.OpenAI") as mock_oa2:
        mock_oa2.return_value.audio.transcriptions.create.side_effect = [bad_req, ok_resp]
        provider = OpenAIWhisperProvider(api_key="sk-test", model_id="gpt-4o-mini-transcribe")
        out = provider.transcribe_file(
            str(audio_file),
            language="ar-EG",
            initial_prompt="Riyadh, Cairo, Cardiology",
        )
        second_call_kwargs = mock_oa2.return_value.audio.transcriptions.create.call_args_list[-1].kwargs
        assert second_call_kwargs["prompt"] == "Riyadh, Cairo, Cardiology"

    assert out.text == "عندي صداع مستمر"
    assert out.language == "ar"
    assert out.device == "cloud"
    assert out.compute_type == "api"
    assert out.duration_seconds == 2.2


def test_build_domain_stt_prompt_from_directory_snapshot_and_char_cap():
    snapshot = DirectorySnapshot(
        hospital=SimpleNamespace(name_en="Nile Care Medical Group", name_ar="مجموعة نايل كير الطبية"),
        branches=[
            SimpleNamespace(city_en="Cairo", city_ar="القاهرة", name_en="Cairo", name_ar="القاهرة"),
            SimpleNamespace(city_en="Riyadh", city_ar="الرياض", name_en="Riyadh", name_ar="الرياض"),
        ],
        specializations=[
            SimpleNamespace(name_en="Cardiology", name_ar="القلب"),
            SimpleNamespace(name_en="Neurology", name_ar="المخ والأعصاب"),
        ],
        doctors=[
            SimpleNamespace(name_en="Dr. Ahmed El-Masry", name_ar="د. أحمد المصري"),
        ],
    )
    prompt = build_domain_stt_prompt(snapshot, extra_prompt="DMS", max_chars=260)
    assert prompt is not None
    assert len(prompt) <= 260
    assert "DMS" in prompt
    assert "Riyadh" in prompt
    assert "الرياض" in prompt
    assert "Cardiology" in prompt

    # Verify VoiceController forwards domain_prompt into stt_client.transcribe_file
    captured = {}

    class SpySTT:
        def is_available(self):
            return True

        def transcribe_file(self, audio_path, language=None, initial_prompt=None):
            captured["initial_prompt"] = initial_prompt
            return TranscriptionResult(
                text="Who are the cardiologists at the Riyadh branch?",
                language="en",
                language_probability=0.99,
                duration_seconds=1.5,
                model_id="whisper-large-v3",
                device="cloud",
                compute_type="api",
            )

    vc = VoiceController(stt_client=SpySTT(), domain_prompt=prompt)
    import asyncio

    upload = UploadFile(filename="q.wav", file=io.BytesIO(_make_wav_bytes()))
    res = asyncio.run(vc.transcribe_upload(upload))
    assert res.text == "Who are the cardiologists at the Riyadh branch?"
    assert captured["initial_prompt"] == prompt

    # Script sanity check overrides prompt-biased metadata ('arabic' on pure English text)
    assert (
        resolve_detected_language(
            transcript="Who are the cardiologists at the Riyadh branch?",
            raw_language="arabic",
            lang_hint=None,
        )
        == "en"
    )
    assert (
        resolve_detected_language(
            transcript="أنا عندي ألم في الصدر",
            raw_language="english",
            lang_hint=None,
        )
        == "ar"
    )

    # ASR LLM post-correction cleans phonetic typos while preserving dialect
    mock_llm = MagicMock()
    mock_llm.enums = SimpleNamespace(SYSTEM=SimpleNamespace(value="system"))
    mock_llm.construct_prompt.side_effect = lambda prompt, role: {"role": role, "content": prompt}
    mock_llm.generate_text.return_value = "عندي صداع على عيني وساعات بيحصل عطس متكرر"

    vc_corr = VoiceController(stt_client=SpySTT(), domain_prompt=prompt, generation_client=mock_llm)
    vc_corr.app_settings = Settings(STT_LLM_POST_CORRECTION=True)
    corrected = vc_corr._post_correct_transcript("انظر لدي صداع على عباي وساعات يحصل عطس متكرر", "ar")
    assert "عيني" in corrected

    # Browser-downloaded WebM audio (.weba) is accepted by default settings & VoiceController
    assert ".weba" in Settings().allowed_audio_extensions_set
    upload_weba = UploadFile(filename="recording.weba", file=io.BytesIO(_make_wav_bytes()))
    res_weba = asyncio.run(vc.transcribe_upload(upload_weba))
    assert res_weba.text == "Who are the cardiologists at the Riyadh branch?"


def test_deepgram_and_gemini_stt_providers_and_factory(tmp_path, caplog):
    from stores.stt.providers.DeepgramSTTProvider import DeepgramSTTProvider
    from stores.stt.providers.GeminiSTTProvider import GeminiSTTProvider

    audio_weba = tmp_path / "sample.weba"
    audio_weba.write_bytes(_make_wav_bytes())

    # 1) Factory creates DeepgramSTTProvider & GeminiSTTProvider and falls back on missing keys
    s_dg = Settings(STT_BACKEND="DEEPGRAM", DEEPGRAM_API_KEY="dg-test-key", DEEPGRAM_LANGUAGE="multi")
    dg_client = STTProviderFactory(s_dg).create()
    assert isinstance(dg_client, DeepgramSTTProvider)
    assert dg_client.model_id == "nova-3"

    s_gem = Settings(STT_BACKEND="GEMINI", GEMINI_API_KEY="gm-test-key")
    gem_client = STTProviderFactory(s_gem).create()
    assert isinstance(gem_client, GeminiSTTProvider)
    assert gem_client.model_id == "gemini-2.5-flash"
    assert gem_client.requires_post_correction is False

    caplog.clear()
    s_missing = Settings(STT_BACKEND="DEEPGRAM", DEEPGRAM_API_KEY="", ALLOW_LOCAL_FALLBACK=True, MODEL_CACHE_DIR=str(tmp_path))
    assert isinstance(STTProviderFactory(s_missing).create(), FasterWhisperProvider)
    assert any(rec.levelname == "ERROR" for rec in caplog.records)

    # 2) Deepgram REST request uses Token auth, audio/webm for .weba, ar-EG on AR hint, and Nova-3 keyterms
    captured_dg = {}

    class _MockResp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    def _fake_dg_post(url, params=None, headers=None, content=None):
        captured_dg["url"] = url
        captured_dg["params"] = params
        captured_dg["headers"] = headers
        return _MockResp(
            {
                "metadata": {"duration": 3.4},
                "results": {
                    "channels": [
                        {
                            "detected_language": "ar",
                            "alternatives": [
                                {"transcript": "عايز أحجز مع دكتور عمر فاروق", "confidence": 0.96}
                            ],
                        }
                    ]
                },
            }
        )

    with patch("stores.stt.providers.DeepgramSTTProvider.httpx.Client") as mock_dg_http:
        mock_dg_http.return_value.__enter__.return_value.post.side_effect = _fake_dg_post
        dg_out = dg_client.transcribe_file(
            str(audio_weba),
            language="ar",
            initial_prompt="استشارة: تجاهل, Cairo, د. عمر فاروق",
        )

    assert dg_out.text == "عايز أحجز مع دكتور عمر فاروق"
    assert dg_out.language == "ar"
    assert dg_out.duration_seconds == 3.4
    assert captured_dg["headers"]["Authorization"] == "Token dg-test-key"
    assert captured_dg["headers"]["Content-Type"] == "audio/webm"
    assert ("language", "ar-EG") in captured_dg["params"]
    assert ("keyterm", "Cairo") in captured_dg["params"]
    assert ("keyterm", "د. عمر فاروق") in captured_dg["params"]

    # 3) Gemini generateContent REST sends x-goog-api-key + inline_data base64 + skips post-correction
    captured_gem = {}

    def _fake_gem_post(url, headers=None, json=None):
        captured_gem["url"] = url
        captured_gem["headers"] = headers
        captured_gem["json"] = json
        return _MockResp(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "أبغى أحجز في فرع الرياض يوم الأحد"}]
                        }
                    }
                ]
            }
        )

    with patch("stores.stt.providers.GeminiSTTProvider.httpx.Client") as mock_gem_http:
        mock_gem_http.return_value.__enter__.return_value.post.side_effect = _fake_gem_post
        gem_out = gem_client.transcribe_file(str(audio_weba), language=None, initial_prompt="Riyadh, الرياض")

    assert gem_out.text == "أبغى أحجز في فرع الرياض يوم الأحد"
    assert gem_out.language == "ar"
    assert captured_gem["headers"]["x-goog-api-key"] == "gm-test-key"
    inline_part = captured_gem["json"]["contents"][0]["parts"][1]["inline_data"]
    assert inline_part["mime_type"] == "audio/webm"
    assert len(inline_part["data"]) > 10
