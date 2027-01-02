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
        session_title: Optional[str] = None,
        is_guide_demo: bool = False,
        tenant_id: str = "default",
        channel_type: str = "web",
        model_id: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        cleaned = (message or "").strip()
        active_session_id = (session_id or "").strip() or f"sess_{uuid4().hex[:12]}"

        # Load/create session first so numeric or symbol-only follow-ups inherit the last turn's language
        session = await self.session_model.get_or_create_session(
            session_id=active_session_id,
            tenant_id=tenant_id,
            channel_type=channel_type,
            title=session_title,
        )
        last_turn_lang = (
            session.active_language
            if session.active_language in ("ar", "en")
            else self.app_settings.DEFAULT_LANG
        )
        lang = detect_query_language(cleaned, fallback_lang=last_turn_lang)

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

        # Load active sliding window messages & existing bookings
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
            fallback_lang=last_turn_lang,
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
            tenant_id=tenant_id,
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

        user_meta = {"is_guide_demo": True} if is_guide_demo else {}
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
                user_metadata=user_meta,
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
                user_metadata=user_meta,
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
        tenant_id: str = "default",
    ) -> Tuple[Dict[str, Any], str, Dict[str, Any], Dict[str, Any]]:
        intent = routed.intent
        lang = routed.language

        base_slots = dict(slots)
        ranked_geo_branches: List[Tuple[Any, float]] = []
        geo_lat = routed.user_lat if routed.user_lat is not None else base_slots.get("user_lat")
        geo_lon = routed.user_lon if routed.user_lon is not None else base_slots.get("user_lon")
        geo_country = routed.user_country or base_slots.get("active_country")
        geo_label = routed.user_location_query or base_slots.get("user_location_query")
        if geo_lat is not None and geo_lon is not None:
            ranked_geo_branches = DirectoryMatcher.rank_branches_by_proximity(
                float(geo_lat),
                float(geo_lon),
                snapshot.branches,
                country_hint=geo_country,
            )
            if ranked_geo_branches:
                nearest_b = ranked_geo_branches[0][0]
                base_slots["nearest_branch_code"] = nearest_b.code
                base_slots["user_lat"] = float(geo_lat)
                base_slots["user_lon"] = float(geo_lon)
                if geo_label:
                    base_slots["user_location_query"] = geo_label
                if geo_country:
                    base_slots["active_country"] = geo_country
                elif getattr(nearest_b, "country_en", None):
                    base_slots["active_country"] = nearest_b.country_en

        if intent == IntentType.LIST_BRANCHES:
            payload, new_slots = await self.action_controller.list_branches(
                snapshot=snapshot,
                slots=base_slots,
                lang=lang,
                branch_query=routed.branch_query,
                wants_nearest=routed.wants_nearest,
                user_location_query=routed.user_location_query,
                user_lat=routed.user_lat,
                user_lon=routed.user_lon,
                user_country=routed.user_country,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_SPECIALIZATIONS:
            clean_slots = dict(slots)
            for key in (
                "suggested_specialty_code",
                "suggested_specialty_codes",
                "specialty_code",
                "doctor_code",
            ):
                clean_slots.pop(key, None)
            if routed.branch_query is None:
                clean_slots.pop("branch_code", None)
            clean_slots["booking_state"] = "idle"
            payload, new_slots = await self.action_controller.list_specializations(
                snapshot=snapshot,
                branch_query=routed.branch_query,
                specialty_query=routed.specialty_query,
                slots=clean_slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_DOCTORS:
            clean_slots = dict(slots)
            for key in ("suggested_specialty_code", "suggested_specialty_codes", "doctor_code"):
                clean_slots.pop(key, None)
            if routed.specialty_query:
                clean_slots.pop("specialty_code", None)
            if routed.branch_query is None:
                clean_slots.pop("branch_code", None)
            payload, new_slots = await self.action_controller.list_doctors(
                snapshot=snapshot,
                branch_query=routed.branch_query,
                specialty_query=routed.specialty_query,
                doctor_query=routed.doctor_query,
                slots=clean_slots,
                lang=lang,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.LIST_BOOKINGS:
            payload, new_slots = await self.action_controller.list_bookings(
                session_id=session_id,
                snapshot=snapshot,
                slots=slots,
                lang=lang,
                tenant_id=tenant_id,
            )
            return payload, "action", new_slots, {"sources": []}

        if intent == IntentType.BOOK_APPOINTMENT:
            effective_branch_q = routed.branch_query
            if (
                effective_branch_q is None
                and routed.doctor_query is None
                and not base_slots.get("branch_code")
            ):
                effective_branch_q = (
                    base_slots.get("nearest_branch_code")
                    or base_slots.get("active_country")
                    or (routed.user_country if routed.wants_nearest else None)
                )
            payload, new_slots = await self.action_controller.book_appointment(
                session_id=session_id,
                tenant_id=tenant_id,
                snapshot=snapshot,
                doctor_query=routed.doctor_query,
                specialty_query=routed.specialty_query,
                branch_query=effective_branch_q,
                patient_note=routed.patient_note,
                patient_name=routed.patient_name,
                patient_phone=routed.patient_phone,
                patient_age=routed.patient_age,
                patient_location=routed.patient_location,
                visit_type=routed.visit_type,
                preferred_day=routed.preferred_day,
                preferred_date=routed.preferred_date,
                slots=base_slots,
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
                snapshot=snapshot,
                slots=base_slots,
            )
            new_slots = dict(base_slots)
            mentioned_docs = DirectoryMatcher.find_matching_doctors(
                answer, snapshot.doctors
            ) or DirectoryMatcher.find_matching_doctors(message, snapshot.doctors)
            if mentioned_docs:
                new_slots["suggested_doctor_codes"] = [d.code for d in mentioned_docs[:4]]
            return {"answer": answer}, "text", new_slots, {"sources": []}

        # Default: MEDICAL_QUESTION -> RAG grounded text response
        scoped_specs_summary = specializations_summary
        scoped_branches_summary = branches_summary

        def _format_branch_directory(target_branches) -> str:
            parts = []
            for b in target_branches:
                b_label = b.name_ar if lang == "ar" else b.name_en
                c_label = (
                    (b.country_ar if lang == "ar" else b.country_en)
                    if getattr(b, "country_en", None) or getattr(b, "country_ar", None)
                    else ""
                )
                b_docs = [d for d in snapshot.doctors if d.branch_id == b.id]
                spec_map: Dict[str, List[str]] = {}
                for d in b_docs:
                    sp = d.specialization
                    sp_name = (
                        (sp.name_ar if lang == "ar" else sp.name_en) if sp else ""
                    )
                    doc_name = d.name_ar if lang == "ar" else d.name_en
                    if sp_name:
                        spec_map.setdefault(sp_name, []).append(doc_name)
                spec_str = "; ".join(f"{k}: {', '.join(v)}" for k, v in spec_map.items())
                phone_part = f" | {b.phone}" if getattr(b, "phone", None) else ""
                loc_header = f"{b_label} ({c_label}{phone_part})" if c_label else f"{b_label}{phone_part}"
                parts.append(f"{loc_header} -> [{spec_str}]")
            return " | ".join(parts)

        matched_medical_branches = (
            DirectoryMatcher.find_matching_branches(routed.branch_query, snapshot.branches)
            if routed.branch_query
            else []
        )
        if len(matched_medical_branches) == 1:
            branch_match = matched_medical_branches[0]
            if lang == "ar":
                scoped_branches_summary = f"الفرع المطلوب: {branch_match.name_ar} (كل الفروع: {branches_summary})"
                scoped_specs_summary = (
                    f"التخصصات والأطباء الحقيقيون في فرع {branch_match.name_ar} فقط: "
                    + _format_branch_directory([branch_match])
                )
            else:
                scoped_branches_summary = f"Requested branch: {branch_match.name_en} (All branches: {branches_summary})"
                scoped_specs_summary = (
                    f"Specializations & VERIFIED doctors at {branch_match.name_en} ONLY: "
                    + _format_branch_directory([branch_match])
                )
        elif ranked_geo_branches:
            # Filter out distant cities (>80 km) whenever local metro branches exist near the user
            top_country = getattr(ranked_geo_branches[0][0], "country_en", None)
            same_country_ranked = [
                (b, km)
                for b, km in ranked_geo_branches
                if not top_country or getattr(b, "country_en", None) == top_country
            ] or ranked_geo_branches
            metro_nearby = [(b, km) for b, km in same_country_ranked if km <= 80.0]
            geo_scope = metro_nearby if metro_nearby else same_country_ranked[:2]
            loc_txt = geo_label or (
                geo_scope[0][0].name_ar if lang == "ar" else geo_scope[0][0].name_en
            )
            if lang == "ar":
                order_txt = "، ".join(
                    f"{b.name_ar} (~{round(km)} كم)" for b, km in geo_scope
                )
                scoped_branches_summary = (
                    f"موقع المريض: {loc_txt}. الفروع الأقرب مرتبة بالمسافة: {order_txt}. "
                    "ابدأ بترشيح أطباء الفرع الأقرب أولاً ولا تذكر فروعاً بعيدة إلا إذا كان التخصص غير متاح في الفرع الأقرب."
                )
                scoped_specs_summary = (
                    f"الأطباء المتاحون في أقرب فروع لموقع المريض ({loc_txt}): "
                    + _format_branch_directory([b for b, _ in geo_scope])
                )
            else:
                order_txt = ", ".join(
                    f"{b.name_en} (~{round(km)} km)" for b, km in geo_scope
                )
                scoped_branches_summary = (
                    f"Patient location: {loc_txt}. Nearest branches by distance: {order_txt}. "
                    "Recommend doctors from the closest branch first; omit faraway branches unless needed."
                )
                scoped_specs_summary = (
                    f"VERIFIED doctors at nearest branches to {loc_txt}: "
                    + _format_branch_directory([b for b, _ in geo_scope])
                )
        elif len(matched_medical_branches) > 1:
            first_c = matched_medical_branches[0]
            c_name = (
                first_c.country_ar
                if lang == "ar" and getattr(first_c, "country_ar", None)
                else (getattr(first_c, "country_en", None) or routed.branch_query)
            )
            scoped_branches_summary = (
                f"الدولة/المنطقة المطلوبة: {c_name}"
                if lang == "ar"
                else f"Requested country/region: {c_name}"
            )
            scoped_specs_summary = (
                f"الفروع والتخصصات والأطباء الحقيقيون في {c_name} فقط: "
                if lang == "ar"
                else f"Branches, specializations & VERIFIED doctors in {c_name} ONLY: "
            ) + _format_branch_directory(matched_medical_branches)
        else:
            if lang == "ar":
                scoped_branches_summary = (
                    f"الفروع المتاحة: {branches_summary}. "
                    "تنبيه مهم: المريض لم يذكر مدينته أو منطقته بعد؛ قدّم الإرشاد الطبي والتخصص الأنسب فقط ثم اسأله بلطف عن مدينته أو منطقته أو الفرع المفضل لترشيح أقرب طبيب مناسب له دون سرد جميع الفروع دفعة واحدة."
                )
                scoped_specs_summary = (
                    f"دليل التخصصات والأطباء الحقيقيين حسب الفرع والدولة: {_format_branch_directory(snapshot.branches)}"
                )
            else:
                scoped_branches_summary = (
                    f"Available branches: {branches_summary}. "
                    "Note: The patient has not shared their city or branch yet; give clinical guidance and the suitable specialty first, then warmly ask which city/area or branch they prefer before dumping all branches."
                )
                scoped_specs_summary = (
                    f"VERIFIED specializations & doctors by branch/country: {_format_branch_directory(snapshot.branches)}"
                )

        usage: Dict[str, Any] = {}
        answer, docs, nlp_meta = self.nlp_controller.answer_medical_question(
            query=message,
            hospital_name=hospital_name,
            branches_summary=scoped_branches_summary,
            specializations_summary=scoped_specs_summary,
            retrieval_query=routed.standalone_query or message,
            chat_history=chat_history,
            usage_out=usage,
            model_id=model_id,
        )

        # Infer recommended specialty(ies) and mentioned doctors into Belief State without silent lock
        new_slots = dict(base_slots)
        matched_specs = DirectoryMatcher.infer_specialties_in_text(
            answer, snapshot.specializations
        ) or DirectoryMatcher.infer_specialties_in_text(message, snapshot.specializations)
        if len(matched_specs) == 1:
            new_slots["suggested_specialty_code"] = matched_specs[0].code
            new_slots["suggested_specialty_codes"] = [matched_specs[0].code]
        elif len(matched_specs) > 1:
            new_slots.pop("suggested_specialty_code", None)
            new_slots["suggested_specialty_codes"] = [s.code for s in matched_specs[:3]]
        mentioned_docs = DirectoryMatcher.find_matching_doctors(
            answer, snapshot.doctors
        ) or DirectoryMatcher.find_matching_doctors(message, snapshot.doctors)
        if mentioned_docs:
            new_slots["suggested_doctor_codes"] = [d.code for d in mentioned_docs[:4]]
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
        snapshot: Optional[DirectorySnapshot] = None,
        slots: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Handles greetings, capability queries, recall, and DB-grounded conversational clarifications."""
        if _GREETING_RE.match((message or "").strip()) or self.generation_client is None:
            return _greeting_reply(lang=lang, hospital_name=hospital_name, message=message)

        verified_dir_xml = ""
        if snapshot is not None:
            branches_str = "; ".join(
                f"{b.name_ar if lang == 'ar' else b.name_en} "
                f"({getattr(b, 'country_ar', None) or '' if lang == 'ar' else getattr(b, 'country_en', None) or ''}) — "
                f"{b.address_ar if lang == 'ar' else b.address_en}"
                + (
                    f" — {'الهاتف' if lang == 'ar' else 'Phone'}: {b.phone}"
                    if getattr(b, "phone", None)
                    else ""
                )
                for b in snapshot.branches
            )
            doctors_str = "; ".join(
                f"{d.name_ar if lang == 'ar' else d.name_en} | "
                f"{(d.title_ar if lang == 'ar' else d.title_en) or ''} | "
                f"{(d.specialization.name_ar if lang == 'ar' else d.specialization.name_en) if d.specialization else ''} | "
                f"{(d.branch.name_ar if lang == 'ar' else d.branch.name_en) if d.branch else ''} | "
                f"{', '.join(d.available_days or [])}"
                for d in snapshot.doctors
            )
            verified_dir_xml = (
                f"\n<verified_directory>\n"
                f"<branches>{branches_str}</branches>\n"
                f"<doctors>{doctors_str}</doctors>\n"
                f"</verified_directory>\n"
            )

        state_xml = ""
        if slots:
            brief_state = {
                "active_country": slots.get("active_country"),
                "user_location": slots.get("user_location_query"),
                "nearest_branch": slots.get("nearest_branch_code"),
                "suggested_specialty": slots.get("suggested_specialty_code"),
                "suggested_specialties": slots.get("suggested_specialty_codes") or [],
            }
            state_xml = f"\n<session_state>{json.dumps(brief_state, ensure_ascii=False)}</session_state>\n"

        emergency_nums = (
            self.app_settings.EMERGENCY_NUMBERS_AR
            if lang == "ar"
            else self.app_settings.EMERGENCY_NUMBERS_EN
        )

        sys_prompt = (
            "<role>\n"
            f"أنت المساعد الطبي الذكي لـ {hospital_name}. أجب بالعربية الفصحى الواضحة وبأسلوب مهني ودافئ وموجز.\n"
            "</role>\n"
            "<grounding_rules>\n"
            f"- التزم باسم الجهة كما هو ({hospital_name}) دون تبديله، وإذا لم يذكر المستخدم فرعاً محدداً فتحدث عن فروعنا ومراكزنا الطبية بشكل عام.\n"
            f"- أرقام الإسعاف/الطوارئ المعتمدة: {emergency_nums}. عند ذكر رقم هاتف أي فرع، التزم حصراً بالرقم المكتوب في `<verified_directory>` ويُمنع منعاً باتاً تأليف أي رقم هاتف غير موجود.\n"
            "- عقد بيانات الحجز الإلزامية: تأكيد أي موعد يتطلب (1) الاسم الكامل، (2) رقم موبايل مصري أو سعودي صحيح، (3) نوع الزيارة (كشف جديد / متابعة / استشارة)، (4) اليوم المناسب من أيام عمل الطبيب. لا تَعِد المريض أبداً بأن اليوم وحده يكفي لتأكيد الحجز.\n"
            "- إذا طلب المستخدم ترشيح طبيب قبل الحجز ولم يكن موقعه أو أقرب فرع معروفاً في `<session_state>`، اسأله بلطف عن مدينته أو منطقته الحالية (أو الفرع المفضل) مع ذكر التخصص المقترح إن وجد، حتى ترشح له أقرب طبيب متاح. أما إذا كان موقعه/أقرب فرع معروفاً، فرشّح له الأطباء الحقيقيين من هذا الفرع الأقرب أولاً.\n"
            "- إذا سأل المستخدم توضيحاً عن فرع أو أقرب فرع أو طبيب مقترح (مثل: من هو الطبيب، درجته العلمية، فرعه، أو أيام عمله)، أجب مباشرة وبأمانة من `<verified_directory>` و`<conversation_history>` فقط، وفي نهاية ردك اسأله بلطف هل يود استكمال بيانات حجز الموعد.\n"
            "- يُمنع منعاً باتاً تأليف أي درجات علمية أو تقييمات أو أسماء أطباء أو أرقام هواتف أو فروع غير موجودة في `<verified_directory>` أو سجل المحادثة.\n"
            "- إذا سأل المستخدم عن قدراتك أو حدودك:\n"
            "  • ما يمكنك فعله: تقديم إرشادات طبية أولية مبنية على الدليل الطبي للمستشفى عند وصف الأعراض، التنبيه لعلامات الطوارئ، استعراض الفروع والتخصصات والأطباء المتاحين، وحجز موعد مؤكد.\n"
            "  • حدودك: لا تشخّص الأمراض تشخيصاً نهائياً، ولا تصف أدوية، ولا تغني عن الكشف السريري أو قسم الطوارئ.\n"
            "- إذا كان الطلب خارج النطاق الطبي أو خدمات المستشفى، اعتذر بلطف.\n"
            "</grounding_rules>"
            + verified_dir_xml
            + state_xml
            if lang == "ar"
            else (
                "<role>\n"
                f"You are the medical assistant at {hospital_name}. Respond clearly, warmly, and concisely in English.\n"
                "</role>\n"
                "<grounding_rules>\n"
                f"- Verified emergency numbers: {emergency_nums}. When citing any branch phone number, use ONLY the exact phone number in `<verified_directory>`; NEVER invent a phone number.\n"
                "- Mandatory booking intake contract: confirming an appointment requires (1) patient full name, (2) valid Egyptian or Saudi mobile number, (3) visit type (first visit / follow-up / consultation), and (4) an available day from the doctor's schedule. NEVER tell the patient that only a day is needed.\n"
                "- If the user asks to recommend a doctor before booking and `<session_state>` has no location/nearest branch yet, warmly ask which city/area or branch they prefer (mentioning the suggested specialty if available) so you can recommend the closest verified physician. If a nearest branch is already known, recommend verified doctors from that closest branch first.\n"
                "- If the user asks clarifying or evaluative questions about a suggested branch, proximity, or physician (role/title, specialty, branch, available days), answer factually using ONLY `<verified_directory>` and conversation history, and invite them to complete the booking details if they wish to proceed.\n"
                "- NEVER fabricate doctor credentials, ratings, phone numbers, names, or branches not present in `<verified_directory>` or conversation history.\n"
                "- If the user asks how you can help or your limits:\n"
                "  • Capabilities: hospital-grounded clinical guidance, urgent red-flag triage, exploring verified branches/specialties/doctors, and booking verified appointments.\n"
                "  • Limits: no definitive diagnoses, no prescriptions, and no replacement for an in-person exam or emergency care.\n"
                "- Politely decline requests unrelated to healthcare or the hospital.\n"
                "</grounding_rules>"
                + verified_dir_xml
                + state_xml
            )
        )
        messages = [
            self.generation_client.construct_prompt(
                prompt=sys_prompt, role=self.generation_client.enums.SYSTEM.value
            )
        ] + list(chat_history)
        try:
            reply = self.generation_client.generate_text(
                prompt=f"<user_message>\n{message}\n</user_message>",
                chat_history=messages,
                max_output_tokens=self.app_settings.GENERATION_DEFAULT_MAX_TOKENS,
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
