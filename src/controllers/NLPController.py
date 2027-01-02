import inspect
import logging
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from controllers.BaseController import BaseController
from controllers.process.ChunkBuilder import KBChunk
from helpers.guardrails import (
    build_emergency_instruction,
    check_text_safety,
    detect_medical_red_flags,
    detect_query_language,
    get_output_language,
    resolve_safe_fallback_refusal,
)
from helpers.middleware import get_request_id
from models.db_schemes.rag import RetrievedDocument
from stores.llm.LLMEnums import DocumentTypeEnum
from stores.llm.providers.LocalFastEmbedProvider import infer_embedding_size

logger = logging.getLogger("dms_medical.nlp")


class NLPController(BaseController):
    """Coordinates vector indexing, semantic retrieval, and grounded medical RAG answering."""

    DEFAULT_COLLECTION = "medical_knowledge_base"

    def __init__(
        self,
        vectordb_client,
        embedding_client,
        generation_client=None,
        template_parser=None,
    ):
        super().__init__()
        self.vectordb_client = vectordb_client
        self.embedding_client = embedding_client
        self.generation_client = generation_client
        self.template_parser = template_parser

    def index_kb_chunks(
        self,
        chunks: List[KBChunk],
        collection_name: str = DEFAULT_COLLECTION,
        do_reset: bool = False,
        embed_model: Optional[str] = None,
    ) -> int:
        if not chunks:
            return 0

        target_model = embed_model or getattr(self.embedding_client, "embedding_model_id", None)
        texts = [c.text for c in chunks]
        metadata = [c.metadata for c in chunks]
        record_ids = [
            str(
                uuid.uuid5(
                    uuid.NAMESPACE_OID,
                    f"{c.metadata.get('source', '')}:{idx}:{c.text[:80]}",
                )
            )
            for idx, c in enumerate(chunks)
        ]

        vectors = self.embedding_client.embed_text(
            text=texts,
            document_type=DocumentTypeEnum.DOCUMENT.value,
            model_id=target_model,
        )
        if not vectors or not vectors[0]:
            return 0

        embedding_size = len(vectors[0]) or infer_embedding_size(
            target_model, getattr(self.embedding_client, "embedding_size", 384) or 384
        )

        self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=embedding_size,
            do_reset=do_reset,
        )

        ok = self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            vectors=vectors,
            metadata=metadata,
            record_ids=record_ids,
        )
        return len(chunks) if ok else 0

    def search_medical_kb(
        self,
        query: str,
        limit: int = 4,
        collection_name: str = DEFAULT_COLLECTION,
        score_threshold: Optional[float] = 0.25,
        embed_model: Optional[str] = None,
        lang: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        if not query or not query.strip():
            return []

        target_model = embed_model or getattr(self.embedding_client, "embedding_model_id", None)
        vector = self.embedding_client.embed_text(
            text=query,
            document_type=DocumentTypeEnum.QUERY.value,
            model_id=target_model,
        )
        if not vector:
            return []

        get_size = getattr(self.vectordb_client, "get_collection_vector_size", None)
        if callable(get_size):
            existing_size = get_size(collection_name=collection_name)
            if existing_size is not None and existing_size != len(vector):
                logger.error(
                    "Vector dimension mismatch for collection '%s': indexed=%s, query_embed(%s)=%s. "
                    "Re-run src/scripts/seed_and_index.py after changing EMBEDDING_MODEL_ID.",
                    collection_name,
                    existing_size,
                    target_model,
                    len(vector),
                )
                return []

        resolved_lang = lang if lang in ("en", "ar") else detect_query_language(query)
        search_params = inspect.signature(self.vectordb_client.search_by_vector).parameters
        if "metadata_filter" in search_params:
            hits = self.vectordb_client.search_by_vector(
                collection_name=collection_name,
                vector=vector,
                limit=limit,
                score_threshold=score_threshold,
                metadata_filter={"lang": resolved_lang},
            )
            if hits:
                return hits

        return self.vectordb_client.search_by_vector(
            collection_name=collection_name,
            vector=vector,
            limit=limit,
            score_threshold=score_threshold,
        )

    def answer_medical_question(
        self,
        query: str,
        hospital_name: Optional[str] = None,
        branches_summary: Optional[str] = None,
        specializations_summary: Optional[str] = None,
        retrieval_query: Optional[str] = None,
        chat_history: Optional[List[Dict[str, str]]] = None,
        limit: Optional[int] = None,
        score_threshold: Optional[float] = None,
        usage_out: Optional[Dict[str, Any]] = None,
        model_id: Optional[str] = None,
    ) -> Tuple[str, List[RetrievedDocument], Dict[str, Any]]:
        """
        Executes 3-layer guarded medical RAG:
        1. Input keyword safety guardrail + language detection
        2. Medical red-flag check + Qdrant KB retrieval + grounded bilingual LLM generation
        3. Output anti-jailbreak verification
        """
        resolved_hospital = hospital_name or self.app_settings.APP_NAME
        resolved_branches = branches_summary or ""
        resolved_specs = specializations_summary or ""
        resolved_limit = limit if limit is not None else self.app_settings.RAG_TOP_K
        resolved_threshold = (
            score_threshold
            if score_threshold is not None
            else self.app_settings.RAG_SCORE_THRESHOLD
        )

        lang = detect_query_language(query)
        meta: Dict[str, Any] = {
            "language": lang,
            "guardrail_blocked": False,
            "is_emergency": False,
            "red_flags": [],
        }

        # Layer 1: Input safety filter
        if self.app_settings.GUARDRAILS_KEYWORD_FILTER_ENABLED:
            safety = check_text_safety(query)
            if not safety.is_safe:
                meta["guardrail_blocked"] = True
                meta["guardrail_category"] = safety.category
                refusal = resolve_safe_fallback_refusal(
                    lang, resolved_hospital, self.template_parser
                )
                return refusal, [], meta

        # Layer 2: Medical red-flag detection + Vector KB retrieval
        is_emergency = False
        if self.app_settings.MEDICAL_RED_FLAG_DETECTION_ENABLED:
            red_flag_result = detect_medical_red_flags(query)
            is_emergency = red_flag_result.is_emergency
            meta["is_emergency"] = is_emergency
            meta["red_flags"] = red_flag_result.matched_signals

        search_text = (retrieval_query or query).strip()
        fetch_limit = max(resolved_limit + 2, 6)
        try:
            retrieved_docs = self.search_medical_kb(
                query=search_text,
                limit=fetch_limit,
                score_threshold=resolved_threshold,
                lang=lang,
            )
        except Exception as exc:
            logger.exception("Medical KB embedding/retrieval failed [request_id=%s]: %s", get_request_id(), exc)
            meta["embedding_error"] = str(exc)
            answer = (
                "عذراً، تعذر الاتصال بخدمة البحث الطبي مؤقتاً. يرجى المحاولة مرة أخرى بعد قليل أو حجز موعد مع الطبيب المختص."
                if lang == "ar"
                else "Sorry, the medical knowledge retrieval service is temporarily unavailable. Please try again shortly or book an appointment with the appropriate specialist."
            )
            return answer, [], meta

        if not retrieved_docs:
            refusal = resolve_safe_fallback_refusal(
                lang, resolved_hospital, self.template_parser
            )
            return refusal, [], meta

        is_admin_prep_query = bool(
            re.search(
                r"(?:صيام|تحليل|تحاليل|سونار|بطاقة|تأمين|هوية|تحضير|أوراق|مستندات|"
                r"fasting|insurance|prepare|preparation|paperwork|pre-visit)",
                query,
                flags=re.IGNORECASE,
            )
        )
        if not is_admin_prep_query:
            clinical_docs = [
                d
                for d in retrieved_docs
                if "general_triage" not in str(d.metadata.get("source", "")).lower()
            ]
            if clinical_docs:
                retrieved_docs = clinical_docs
        retrieved_docs = retrieved_docs[: max(resolved_limit, 5)]

        emergency_numbers = (
            self.app_settings.EMERGENCY_NUMBERS_AR
            if lang == "ar"
            else self.app_settings.EMERGENCY_NUMBERS_EN
        )
        emergency_instruction = build_emergency_instruction(
            lang, is_emergency, emergency_numbers=emergency_numbers
        )
        system_prompt = self.template_parser.get_for_lang(
            lang,
            "medical",
            "system_prompt",
            {
                "hospital_name": resolved_hospital,
                "branches_summary": resolved_branches,
                "specializations_summary": resolved_specs,
                "emergency_instruction": emergency_instruction,
            },
        )
        docs_text = "\n\n".join(
            self.template_parser.get_for_lang(
                lang,
                "medical",
                "document_prompt",
                {
                    "doc_num": idx + 1,
                    "source": doc.metadata.get("source", "medical_kb"),
                    "chunk_text": self.generation_client.process_text(doc.text),
                },
            )
            for idx, doc in enumerate(retrieved_docs)
        )
        footer_prompt = self.template_parser.get_for_lang(
            lang, "medical", "footer_prompt", {"query": query}
        )
        full_prompt = f"{docs_text}\n\n{footer_prompt}"

        messages = [
            self.generation_client.construct_prompt(
                prompt=system_prompt, role=self.generation_client.enums.SYSTEM.value
            )
        ]
        if chat_history:
            messages.extend(chat_history)

        try:
            answer = self.generation_client.generate_text(
                prompt=full_prompt,
                chat_history=messages,
                usage_out=usage_out,
                model_id=model_id,
                request_id=get_request_id(),
            )
        except Exception as exc:
            logger.exception("Medical RAG generation failed [request_id=%s]: %s", get_request_id(), exc)
            meta["llm_error"] = str(exc)
            answer = (
                "عذراً، تعذر الاتصال بمزود الذكاء الاصطناعي مؤقتاً لإتمام الرد الطبي. يرجى المحاولة مرة أخرى بعد قليل أو حجز موعد مع الطبيب المختص."
                if lang == "ar"
                else "Sorry, the AI generation service is temporarily unavailable. Please try again shortly or book an appointment with the appropriate specialist."
            )
            return answer, retrieved_docs, meta

        # Layer 3: Output safety guardrail
        if answer and self.app_settings.GUARDRAILS_KEYWORD_FILTER_ENABLED:
            out_safety = check_text_safety(answer)
            if not out_safety.is_safe:
                out_lang = get_output_language(answer)
                meta["guardrail_blocked"] = True
                meta["guardrail_category"] = out_safety.category
                answer = resolve_safe_fallback_refusal(
                    out_lang, resolved_hospital, self.template_parser
                )

        if not answer or not answer.strip():
            meta["llm_error"] = "empty_response"
            answer = (
                "عذراً، لم يكتمل الرد من مزود الذكاء الاصطناعي حالياً. يرجى المحاولة مرة أخرى أو حجز موعد مع الطبيب المختص."
                if lang == "ar"
                else "Sorry, the AI generation service returned an empty response. Please try again shortly or book an appointment with the appropriate specialist."
            )

        return answer, retrieved_docs, meta
