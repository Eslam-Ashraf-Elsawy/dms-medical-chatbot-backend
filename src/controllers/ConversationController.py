import json
import logging
from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from controllers.BaseController import BaseController
from controllers.HospitalActionController import HospitalActionController
from controllers.IntentRouter import _GREETING_RE, IntentRouter, IntentType
from controllers.NLPController import NLPController
from helpers.entity_matcher import DirectoryMatcher, DirectorySnapshot
from helpers.exceptions import SessionConflictError
from helpers.guardrails import (
    check_text_safety,
    detect_query_language,
    resolve_safe_fallback_refusal,
)
from helpers.middleware import get_request_id
from models.SessionModel import SessionModel
from stores.llm.LLMInterface import LLMInterface
from stores.llm.templates.template_parser import TemplateParser

logger = logging.getLogger("dms_medical.conversation")


def _greeting_reply(lang: str, hospital_name: str, message: str) -> str:
    lowered = (message or "").strip().lower()
    is_thanks = any(tok in lowered for tok in ("thank", "thanks", "شكر"))
    if lang == "ar":
        if is_thanks:
            return (
                f"العفو! يسعدني دائماً مساعدتك في {hospital_name}. "
                "هل تود الاستفسار عن أي أعراض طبية أو حجز موعد مع أحد أطبائنا؟"
            )
        return (
            f"مرحباً بك في {hospital_name}! أنا مساعدك الطبي الذكي. "
            "يمكنك وصف ما تشعر به من أعراض للحصول على إرشاد طبي أولي، "
            "أو سؤالي عن الفروع والتخصصات والأطباء، أو طلب حجز موعد."
        )
    if is_thanks:
        return (
            f"You're welcome! I'm always happy to help at {hospital_name}. "
            "Would you like to ask about any medical symptoms or book an appointment?"
        )
    return (
        f"Hello and welcome to {hospital_name}! I'm your medical assistant. "
        "You can describe any symptoms for initial medical guidance, ask about our branches, "
        "specializations, and doctors, or book an appointment."
    )


class ConversationController(BaseController):
    """
    Central orchestrator for multi-turn medical conversations:
    guardrails -> session load -> hybrid intent routing -> strict text OR JSON action dispatch -> persistence & summarization.
    """

    def __init__(
        self,
        session_model: SessionModel,
        action_controller: HospitalActionController,
        nlp_controller: NLPController,
        intent_router: IntentRouter,
        generation_client: Optional[LLMInterface] = None,
        template_parser: Optional[TemplateParser] = None,
    ):
        super().__init__()
        self.session_model = session_model
        self.action_controller = action_controller
        self.nlp_controller = nlp_controller
        self.intent_router = intent_router
        self.generation_client = generation_client
        self.template_parser = template_parser

    async def process_message(
        self,
        message: str,
        session_id: Optional[str] = None,
        tenant_id: str = "default",
        channel_type: str = "web",
        model_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cleaned = (message or "").strip()
        active_session_id = (session_id or "").strip() or f"sess_{uuid4().hex[:12]}"
        lang = detect_query_language(cleaned, fallback_lang=self.app_settings.DEFAULT_LANG)

        snapshot = await self.action_controller.load_directory_snapshot()
        hospital = snapshot.hospital
        hospital_name = (
            (hospital.name_ar if lang == "ar" else hospital.name_en)
            if hospital
            else self.app_settings.APP_NAME
        )
        branches_summary = ", ".join(
            (b.name_ar if lang == "ar" else b.name_en) for b in snapshot.branches
        )

        # Layer 1 safety fast-reject before routing or LLM invocation
        if self.app_settings.GUARDRAILS_KEYWORD_FILTER_ENABLED:
            safety = check_text_safety(cleaned)
            if not safety.is_safe:
                refusal = resolve_safe_fallback_refusal(lang, hospital_name, self.template_parser)
                return (
                    {"answer": refusal},
                    {
                        "session_id": active_session_id,
                        "intent": IntentType.GREETING_OR_OTHER.value,
                        "response_type": "text",
                        "language": lang,
                        "guardrail_blocked": True,
                        "guardrail_category": safety.category,
                        "sources": [],
                    },
                )

        # Load session + active sliding window messages
        session = await self.session_model.get_or_create_session(
            session_id=active_session_id,
            tenant_id=tenant_id,
            channel_type=channel_type,
        )
        active_messages = await self.session_model.get_active_messages(session.id)
        existing_bookings = await self.action_controller.hospital_model.list_bookings_by_session(
            active_session_id
        )
        window_size = self.app_settings.CONVERSATION_WINDOW_SIZE
        raw_history = self._build_raw_history(
            summary=session.summary,
            messages=active_messages[-window_size:],
        )

        # Route intent using current state, bookings count, & history
        routed = self.intent_router.route(
            message=cleaned,
            snapshot=snapshot,
            slots=session.slots_json or {},
            history=raw_history,
            summary=session.summary,
            bookings_count=len(existing_bookings),
            model_id=model_id,
            request_id=get_request_id(),
        )
        lang = routed.language
        hospital_name = (
            (hospital.name_ar if lang == "ar" else hospital.name_en)
            if hospital
            else self.app_settings.APP_NAME
        )
        branches_summary = ", ".join(
            (b.name_ar if lang == "ar" else b.name_en) for b in snapshot.branches
        )

        specializations_summary = ", ".join(
            (s.name_ar if lang == "ar" else s.name_en) for s in snapshot.specializations
        )

        provider_history = self._build_provider_history(raw_history)
        payload, response_type, updated_slots, extra_meta = await self._dispatch_intent(
            session_id=active_session_id,
            message=cleaned,
            routed=routed,
            snapshot=snapshot,
            slots=dict(session.slots_json or {}),
            chat_history=provider_history,
            hospital_name=hospital_name,
            branches_summary=branches_summary,
            specializations_summary=specializations_summary,
            model_id=model_id,
        )

        assistant_storage_text = (
            payload["answer"]
            if response_type == "text"
            else json.dumps(payload, ensure_ascii=False)
        )

        # Persist turn with optimistic locking (retry once on transient concurrent conflict)
        try:
            updated_session = await self.session_model.append_turn(
                session_pk=session.id,
                expected_version=session.version,
                user_content=cleaned,
                assistant_content=assistant_storage_text,
                active_language=lang,
                slots_json=updated_slots,
                intent=routed.intent.value,
                response_type=response_type,
                assistant_metadata=extra_meta,
            )
        except SessionConflictError:
            fresh = await self.session_model.get_or_create_session(
                session_id=active_session_id,
                tenant_id=tenant_id,
                channel_type=channel_type,
            )
            updated_session = await self.session_model.append_turn(
                session_pk=fresh.id,
                expected_version=fresh.version,
                user_content=cleaned,
                assistant_content=assistant_storage_text,
                active_language=lang,
                slots_json=updated_slots,
                intent=routed.intent.value,
                response_type=response_type,
                assistant_metadata=extra_meta,
            )

        # Summarize and archive older turns when active window exceeds limit
        if (
            updated_session.messages_count
            >= self.app_settings.CONVERSATION_MAX_MESSAGES_BEFORE_SUMMARY
        ):
            await self._summarize_session_window(updated_session.id, updated_session.summary)

        meta = {
            "session_id": active_session_id,
            "intent": routed.intent.value,
            "response_type": response_type,
            "language": lang,
            "router_source": routed.router_source,
            **extra_meta,
        }
        return payload, meta

    async def _dispatch_intent(
        self,
        session_id: str,
        message: str,
        routed,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        chat_history: List[Dict[str, str]],
        hospital_name: str,
        branches_summary: str,
        specializations_summary: str,
        model_id: Optional[str],
    ) -> Tuple[Dict[str, Any], str, Dict[str, Any], Dict[str, Any]]:
        intent = routed.intent
        lang = routed.language

        if intent == IntentType.LIST_BRANCHES:
            payload, new_slots = await self.action_controller.list_branches(
                snapshot=snapshot,
                slots=slots,
                lang=lang,
                branch_query=routed.branch_query,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_SPECIALIZATIONS:
            payload, new_slots = await self.action_controller.list_specializations(
                snapshot=snapshot,
                branch_query=routed.branch_query,
                specialty_query=routed.specialty_query,
                slots=slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_DOCTORS:
            payload, new_slots = await self.action_controller.list_doctors(
                snapshot=snapshot,
                branch_query=routed.branch_query,
                specialty_query=routed.specialty_query,
                slots=slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_BOOKINGS:
            payload, new_slots = await self.action_controller.list_bookings(
                session_id=session_id,
                snapshot=snapshot,
                slots=slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.BOOK_APPOINTMENT:
            payload, new_slots = await self.action_controller.book_appointment(
                session_id=session_id,
                snapshot=snapshot,
                doctor_query=routed.doctor_query,
                specialty_query=routed.specialty_query,
                branch_query=routed.branch_query,
                patient_note=routed.patient_note,
                slots=slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.GREETING_OR_OTHER:
            answer = self._handle_greeting_or_recall(
                message=message,
                lang=lang,
                hospital_name=hospital_name,
                chat_history=chat_history,
                model_id=model_id,
            )
            return {"answer": answer}, "text", slots, {"sources": []}

        # Default: MEDICAL_QUESTION -> RAG grounded text response
        usage: Dict[str, Any] = {}
        answer, docs, nlp_meta = self.nlp_controller.answer_medical_question(
            query=message,
            hospital_name=hospital_name,
            branches_summary=branches_summary,
            specializations_summary=specializations_summary,
            retrieval_query=routed.standalone_query or message,
            chat_history=chat_history,
            usage_out=usage,
            model_id=model_id,
        )

        # Infer recommended specialty from medical answer/query for multi-turn booking context
        new_slots = dict(slots)
        matched_specs = DirectoryMatcher.infer_specialties_in_text(
            answer, snapshot.specializations
        ) or DirectoryMatcher.infer_specialties_in_text(message, snapshot.specializations)
        if matched_specs:
            new_slots["suggested_specialty_code"] = matched_specs[0].code
        if new_slots.get("booking_state") != "collecting":
            new_slots["booking_state"] = "idle"

        sources = [
            {
                "source": d.metadata.get("source", "medical_kb"),
                "section": d.metadata.get("section", ""),
                "score": round(float(d.score), 4),
            }
            for d in docs
        ]
        extra_meta = {
            "is_emergency": nlp_meta.get("is_emergency", False),
            "red_flags": nlp_meta.get("red_flags", []),
            "guardrail_blocked": nlp_meta.get("guardrail_blocked", False),
            "sources": sources,
            "tokens": usage,
        }
        return {"answer": answer}, "text", new_slots, extra_meta

    @staticmethod
    def _build_raw_history(
        summary: Optional[str], messages: List[Any]
    ) -> List[Dict[str, str]]:
        history: List[Dict[str, str]] = []
        if summary:
            history.append(
                {
                    "role": "system",
                    "content": f"Summary of earlier conversation turns:\n{summary}",
                }
            )
        for m in messages:
            history.append({"role": m.role, "content": m.content})
        return history

    def _build_provider_history(self, raw_history: List[Dict[str, str]]) -> List[Dict[str, str]]:
        if self.generation_client is None:
            return raw_history
        enums = self.generation_client.enums
        role_map = {
            "system": enums.SYSTEM.value,
            "user": enums.USER.value,
            "assistant": enums.ASSISTANT.value,
        }
        return [
            self.generation_client.construct_prompt(
                prompt=item["content"],
                role=role_map.get(item["role"], enums.USER.value),
            )
            for item in raw_history
        ]

    def _handle_greeting_or_recall(
        self,
        message: str,
        lang: str,
        hospital_name: str,
        chat_history: List[Dict[str, str]],
        model_id: Optional[str],
    ) -> str:
        """Handles pure greetings directly and conversational memory recall via chat history."""
        if _GREETING_RE.match((message or "").strip()) or not chat_history or self.generation_client is None:
            return _greeting_reply(lang=lang, hospital_name=hospital_name, message=message)

        sys_prompt = (
            f"أنت المساعد الطبي في {hospital_name}. أجب بالعربية الفصحى على سؤال المريض بالاعتماد على سجل المحادثة السابق فقط. "
            "إذا كان السؤال خارج النطاق الطبي أو المستشفى، اعتذر بلطف."
            if lang == "ar"
            else (
                f"You are the medical assistant at {hospital_name}. Answer the patient's question strictly using "
                "the conversation history above. If the request is unrelated to healthcare or the hospital, politely decline."
            )
        )
        messages = [
            self.generation_client.construct_prompt(
                prompt=sys_prompt, role=self.generation_client.enums.SYSTEM.value
            )
        ] + list(chat_history)
        try:
            reply = self.generation_client.generate_text(
                prompt=message,
                chat_history=messages,
                max_output_tokens=self.app_settings.SUMMARY_MAX_TOKENS,
                temperature=self.app_settings.GENERATION_DEFAULT_TEMPERATURE,
                model_id=model_id,
                request_id=get_request_id(),
            )
            if reply and check_text_safety(reply).is_safe:
                return reply.strip()
        except Exception as exc:
            logger.warning("Conversational recall failed, falling back to greeting: %s", exc)
        return resolve_safe_fallback_refusal(lang, hospital_name, self.template_parser)

    async def _summarize_session_window(
        self, session_pk: int, existing_summary: Optional[str]
    ) -> None:
        keep_n = self.app_settings.CONVERSATION_WINDOW_SIZE
        active = await self.session_model.get_active_messages(session_pk)
        if len(active) <= keep_n:
            return

        older = active[:-keep_n]
        transcript = "\n".join(f"{m.role}: {m.content[:300]}" for m in older)
        new_summary = ""
        if self.generation_client is not None:
            try:
                prompt = (
                    (f"Previous summary:\n{existing_summary}\n\n" if existing_summary else "")
                    + f"Older messages to condense concisely (preserve symptoms, branch, specialty, doctor):\n{transcript}"
                )
                generated = self.generation_client.generate_text(
                    prompt=prompt,
                    max_output_tokens=self.app_settings.SUMMARY_MAX_TOKENS,
                    temperature=self.app_settings.SUMMARY_TEMPERATURE,
                )
                if generated:
                    new_summary = generated.strip()
            except Exception as exc:
                logger.warning("Session summarization failed, using compact fallback: %s", exc)

        if not new_summary:
            new_summary = (
                (existing_summary + "\n" if existing_summary else "")
                + "\n".join(f"{m.role}: {m.content[:140]}" for m in older[-4:])
            ).strip()

        await self.session_model.archive_and_update_summary(
            session_pk=session_pk,
            new_summary=new_summary,
            keep_last_n=keep_n,
        )
