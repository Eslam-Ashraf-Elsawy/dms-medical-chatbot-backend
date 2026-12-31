import json
import logging
import re
from enum import Enum
from typing import Any, Dict, Optional, Sequence

from pydantic import BaseModel, Field, field_validator

from controllers.BaseController import BaseController
from helpers.entity_matcher import (
    DirectoryMatcher,
    DirectorySnapshot,
    normalize_entity_text,
)
from helpers.guardrails import detect_query_language
from stores.llm.LLMInterface import LLMInterface

logger = logging.getLogger("dms_medical.intent_router")


class IntentType(str, Enum):
    MEDICAL_QUESTION = "medical_question"
    BOOK_APPOINTMENT = "book_appointment"
    LIST_BOOKINGS = "list_bookings"
    LIST_DOCTORS = "list_doctors"
    LIST_SPECIALIZATIONS = "list_specializations"
    LIST_BRANCHES = "list_branches"
    GREETING_OR_OTHER = "greeting_or_other"


ACTION_INTENTS = {
    IntentType.BOOK_APPOINTMENT,
    IntentType.LIST_BOOKINGS,
    IntentType.LIST_DOCTORS,
    IntentType.LIST_SPECIALIZATIONS,
    IntentType.LIST_BRANCHES,
}


_NULL_LITERAL_STRINGS = frozenset(
    {
        "",
        "null",
        "none",
        "n/a",
        "na",
        "nil",
        "undefined",
        "unknown",
        "غير محدد",
        "لا يوجد",
    }
)


class RouterLLMOutput(BaseModel):
    intent: IntentType = IntentType.MEDICAL_QUESTION
    doctor_name: Optional[str] = None
    specialty: Optional[str] = None
    branch: Optional[str] = None
    patient_note: Optional[str] = None
    standalone_query: Optional[str] = None

    @field_validator(
        "doctor_name", "specialty", "branch", "patient_note", "standalone_query", mode="before"
    )
    @classmethod
    def _coerce_null_literals(cls, value: Any) -> Any:
        """Convert stringified null placeholders emitted by smaller LLMs into Python None."""
        if not isinstance(value, str):
            return value
        cleaned = value.strip()
        if cleaned.lower() in _NULL_LITERAL_STRINGS:
            return None
        return cleaned


class RouterResult(BaseModel):
    intent: IntentType
    language: str = "en"
    doctor_query: Optional[str] = None
    specialty_query: Optional[str] = None
    branch_query: Optional[str] = None
    patient_note: Optional[str] = None
    standalone_query: str = ""
    router_source: str = "semantic_llm"
    llm_tokens: Dict[str, Any] = Field(default_factory=dict)


# Pure greeting fast-path (avoids unnecessary LLM calls on 1-2 word hellos/thanks)
_GREETING_RE = re.compile(
    r"^(?:hi+|hello+|hey+|good\s+(?:morning|afternoon|evening)|thanks?|thank\s+you|"
    r"السلام\s+عليكم|وعليكم\s+السلام|اهلا(?:\s+بك)?|أهلا(?:\s+بك)?|مرحبا|مرحباً|"
    r"صباح\s+الخير|مساء\s+الخير|شكرا(?:\s+لك)?|شكراً(?:\s+لك)?|تمام\s+شكرا)[!.,؟?\s]*$",
    flags=re.IGNORECASE,
)

# Used ONLY in offline fallback mode when generation_client is unavailable or fails
_FALLBACK_PAST_BOOKINGS_RE = re.compile(
    r"(?:\b(?:my\s+bookings?|my\s+appointments?|what\s+did\s+i\s+book|review.*book)\b|"
    r"(?:حجزت\s+(?:ايه|إيه|مين|مع\s+مين)|حجوزات[ي]?|مواعيد[ي]?|نراجع.*حجز))",
    flags=re.IGNORECASE,
)
_FALLBACK_BOOKING_RE = re.compile(
    r"(?:\b(?:book|booking|appointment|reserve|schedule)\b|"
    r"(?:احجز|احجزلي|حجز|أحجز|نحجز|ميعاد|موعد))",
    flags=re.IGNORECASE,
)
_FALLBACK_DOCTORS_RE = re.compile(
    r"(?:\b(?:doctors?|physicians?|cardiologists?|neurologists?|dermatologists?|"
    r"orthopedists?|pediatricians?|pulmonologists?|ophthalmologists?|gastroenterologists?|internists?)\b|"
    r"(?:دكاتر[ةه]|الدكاتر[ةه]|الدكتر[ةه]|أطباء|الاطباء|الأطباء|طبيب|دكتور))",
    flags=re.IGNORECASE,
)
_FALLBACK_SPECS_RE = re.compile(
    r"(?:\b(?:specializations?|specialties|departments?|clinics?)\b|"
    r"(?:التخصصات|تخصصات|الاقسام|الأقسام|اقسام|العيادات|عيادات))",
    flags=re.IGNORECASE,
)
_FALLBACK_BRANCHES_RE = re.compile(
    r"(?:\b(?:branches|locations?|located|addresses|where\s+are\s+you)\b|"
    r"(?<![\u0621-\u064A])(?:الفروع|فروعكم|فروع|عناوين|العناوين|اماكن|أماكن|فين|موقعكم|مواقع))",
    flags=re.IGNORECASE,
)
_FALLBACK_SYMPTOM_RE = re.compile(
    r"(?:\b(?:pain|ache|headache|fever|cough|dizzy|dizziness|rash|bleeding|vomit|nausea|"
    r"breath|breathing|symptoms?|hurt|hurts|swelling|allergy|sore\s+throat|stomach|knee)\b|"
    r"(?<![\u0621-\u064A])(?:و|ب|ف|ال|وال|بال)?(?:ألم|الم|وجع|صداع|حرار[ةه]|سخون[ةه]|"
    r"كح[ةه]|سعال|دوخ[ةه]|طفح|نزيف|ترجيع|غثيان|ضيق\s+(?:ال)?ت?نفس|أعراض|اعراض|"
    r"تعبان|مريض|حساسية|التهاب|احتقان|مغص|اسهال|إسهال|ركب[ةه]|ركبتي)(?![\u0621-\u064A]))",
    flags=re.IGNORECASE,
)


class IntentRouter(BaseController):
    """
    Semantic Typed Tool-Use Orchestrator (Enterprise Hybrid Pattern):
    - Primary path relies on structured semantic LLM routing across 7 well-defined tools
      using full session state, history, and real hospital directory entities (no regex handcuffs).
    - Entity canonicalization ensures DB-matched entities survive minor LLM spelling slips.
    - Deterministic fallback engages only when no LLM client is configured or an LLM call fails.
    """

    def __init__(self, generation_client: Optional[LLMInterface] = None):
        super().__init__()
        self.generation_client = generation_client

    def route(
        self,
        message: str,
        snapshot: DirectorySnapshot,
        slots: Optional[Dict[str, Any]] = None,
        history: Optional[Sequence[Dict[str, str]]] = None,
        summary: Optional[str] = None,
        bookings_count: int = 0,
        model_id: Optional[str] = None,
        request_id: Optional[str] = None,
    ) -> RouterResult:
        slots = slots or {}
        cleaned = (message or "").strip()
        lang = detect_query_language(cleaned, fallback_lang=self.app_settings.DEFAULT_LANG)

        if _GREETING_RE.match(cleaned):
            return RouterResult(
                intent=IntentType.GREETING_OR_OTHER,
                language=lang,
                standalone_query=cleaned,
                router_source="fast_greeting",
            )

        if self.generation_client is not None:
            llm_result = self._llm_route(
                message=cleaned,
                snapshot=snapshot,
                slots=slots,
                history=history or [],
                summary=summary,
                bookings_count=bookings_count,
                lang=lang,
                model_id=model_id,
                request_id=request_id,
            )
            if llm_result is not None:
                return self._canonicalize_entities(cleaned, llm_result, snapshot)

        return self._deterministic_fallback(cleaned, snapshot, slots, lang)

    def _llm_route(
        self,
        message: str,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        history: Sequence[Dict[str, str]],
        summary: Optional[str],
        bookings_count: int,
        lang: str,
        model_id: Optional[str],
        request_id: Optional[str],
    ) -> Optional[RouterResult]:
        branches_list = ", ".join(f"{b.code} ({b.name_en} / {b.name_ar})" for b in snapshot.branches)
        specs_list = ", ".join(
            f"{s.code} ({s.name_en} / {s.name_ar})" for s in snapshot.specializations
        )
        doctors_list = ", ".join(
            f"{d.name_en} / {d.name_ar} [{d.specialization.code if d.specialization else ''} @ {d.branch.code if d.branch else ''}]"
            for d in snapshot.doctors
        )

        recent_history = list(history)[-6:]
        history_text = "\n".join(f"- {m.get('role')}: {m.get('content')}" for m in recent_history)
        state_view = {
            "booking_state": slots.get("booking_state", "idle"),
            "bookings_count_in_session": bookings_count,
            "collecting_branch": slots.get("branch_code"),
            "collecting_specialty": slots.get("specialty_code"),
            "suggested_specialty_from_medical": slots.get("suggested_specialty_code"),
            "last_viewed_branch": slots.get("last_viewed_branch"),
            "last_viewed_specialty": slots.get("last_viewed_specialty"),
        }

        system_prompt = (
            "You are an enterprise bilingual (Arabic & English) medical assistant orchestrator.\n"
            "Select the single most accurate tool (`intent`) for the user's LATEST message given the full context:\n"
            '1. "medical_question": User describes symptoms, asks about a condition, pre-visit prep, medications/home care, OR asks an implicit medical follow-up (e.g., "What if it doesn\'t improve in 2 days?", "طب لو مخفش أعمل إيه؟", "Is it contagious?").\n'
            '2. "book_appointment": User wants to CREATE or COMPLETE a new appointment booking (e.g., "Book with Dr. X", "Yes, Cairo branch", "احجزلي مع دكتور Y"). Do NOT use this for reviewing past bookings.\n'
            '3. "list_bookings": User asks to REVIEW or CHECK appointments already booked in this session (e.g., "What did I book?", "Show my appointments", "ممكن نراجع مع بعض أنا حجزت إيه بالضبط؟", "حجوزاتي إيه؟").\n'
            '4. "list_doctors": User asks who the doctors/physicians are OR whether doctors exist for a specialty (e.g., "Who are the cardiologists?", "Do you have dental doctors?", "عندكم دكاترة طب الأسنان؟", "مين دكاترة العظام؟"). Always choose this whenever the user asks about doctors/دكاترة/أطباء (without booking), even if the specialty is missing from the directory.\n'
            '5. "list_specializations": User asks WHAT medical specialties/departments/clinics are offered (without asking for doctors/دكاترة/أطباء). NEVER use this for "where" / location / address questions.\n'
            '6. "list_branches": User asks WHERE the hospital/clinics/branches are located OR whether the hospital has a location/clinic/branch in a city ("where ... located", "locations", "addresses", "branches", "phones", "فين", "عنوان", "هل ليكم مكان/فرع في <مدينة>؟", "Do you have a clinic in <city>?"). Always prefer this for any location question.\n'
            '7. "greeting_or_other": Greetings, thanks, off-topic chat, OR conversational recall about non-booking parts of the chat (e.g., "What symptoms did I tell you earlier?").\n\n'
            f"Hospital branches: {branches_list}\n"
            f"Specializations: {specs_list}\n"
            f"Doctors: {doctors_list}\n"
            f"Session state: {json.dumps(state_view, ensure_ascii=False)}\n"
            + (f"Earlier conversation summary: {summary}\n" if summary else "")
            + (f"Recent turns:\n{history_text}\n" if history_text else "")
            + "\nOutput ONLY valid JSON matching:\n"
            '{"intent": "...", "doctor_name": string|null, "specialty": string|null, '
            '"branch": string|null, "patient_note": string|null, "standalone_query": string}\n'
            "Extraction & Grounding Rules (Two-Phase Grounding — CRITICAL):\n"
            "- Output JSON null (NOT the string \"null\" or \"none\") whenever a slot is absent.\n"
            "- For known entities in the hospital lists above, output the canonical DB code.\n"
            "- CLOSED-WORLD NEGATIVE RULE: If the user mentions a city, branch, department/specialty, or doctor NOT in the lists above, extract that exact phrase verbatim as mentioned by the user. NEVER substitute, guess, or force an unlisted entity into the 'closest' listed one.\n"
            "Negative OOV Examples:\n"
            '- User: "Where are your hospital clinics located?" -> {"intent": "list_branches", "doctor_name": null, "specialty": null, "branch": null, "patient_note": null, "standalone_query": "Where are your hospital clinics located?"}\n'
            '- User: "هل ليكم فرع أو عيادة في جدة؟" -> {"intent": "list_branches", "doctor_name": null, "specialty": null, "branch": "جدة", "patient_note": null, "standalone_query": "هل ليكم فرع أو عيادة في جدة؟"}\n'
            '- User: "عندكم قسم المسالك البولية في القاهرة؟" -> {"intent": "list_doctors", "doctor_name": null, "specialty": "المسالك البولية", "branch": "cairo", "patient_note": null, "standalone_query": "عندكم قسم المسالك البولية في القاهرة؟"}\n'
            '- User: "Do you have clinics in Jeddah?" -> {"intent": "list_branches", "doctor_name": null, "specialty": null, "branch": "Jeddah", "patient_note": null, "standalone_query": "Do you have clinics in Jeddah?"}\n'
            "- If booking_state is 'idle' and the user names a specific doctor WITHOUT stating a specialty or branch in their latest message (e.g. switching doctors), set specialty and branch to null.\n"
            "- For implicit medical follow-ups (like 'What if fever persists?'), rewrite standalone_query into a self-contained medical search query preserving symptoms from recent turns."
        )

        usage: Dict[str, Any] = {}
        try:
            raw = self.generation_client.generate_text(
                prompt=f"Latest user message: {message}",
                chat_history=[
                    self.generation_client.construct_prompt(
                        prompt=system_prompt,
                        role=self.generation_client.enums.SYSTEM.value,
                    )
                ],
                max_output_tokens=self.app_settings.ROUTER_MAX_TOKENS,
                temperature=self.app_settings.ROUTER_TEMPERATURE,
                usage_out=usage,
                model_id=model_id,
                request_id=request_id,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            logger.warning("LLM router failed, engaging deterministic fallback: %s", exc)
            return None

        parsed = self._parse_router_json(raw)
        if parsed is None:
            logger.warning("LLM router returned unparseable JSON (%r); engaging fallback.", raw)
            return None

        return RouterResult(
            intent=parsed.intent,
            language=lang,
            doctor_query=parsed.doctor_name or None,
            specialty_query=parsed.specialty or None,
            branch_query=parsed.branch or None,
            patient_note=parsed.patient_note or None,
            standalone_query=(parsed.standalone_query or message).strip(),
            router_source="semantic_llm",
            llm_tokens=usage,
        )

    @staticmethod
    def _canonicalize_entities(
        message: str, llm_res: RouterResult, snapshot: DirectorySnapshot
    ) -> RouterResult:
        """
        Pure data canonicalization (never alters LLM intent):
        - Resolves direct DB matches in the user message to canonical codes (guards against LLM typos).
        - Prevents stale LLM-carried branch/specialty from blocking an explicitly named DB doctor.
        """
        msg_branch = DirectoryMatcher.match_branch(message, snapshot.branches)
        msg_spec = DirectoryMatcher.match_specialization(message, snapshot.specializations)
        msg_docs = DirectoryMatcher.find_matching_doctors(message, snapshot.doctors)

        if msg_branch is not None:
            llm_res.branch_query = msg_branch.code
        elif llm_res.branch_query:
            # Guard against full-sentence copying or hallucinated DB branch on general branch listing
            norm_b = normalize_entity_text(llm_res.branch_query)
            if (
                norm_b == normalize_entity_text(message)
                or len(llm_res.branch_query.split()) > 4
                or "?" in llm_res.branch_query
                or "؟" in llm_res.branch_query
                or (
                    llm_res.intent == IntentType.LIST_BRANCHES
                    and DirectoryMatcher.match_branch(llm_res.branch_query, snapshot.branches)
                    is not None
                )
            ):
                llm_res.branch_query = None

        if msg_spec is not None:
            llm_res.specialty_query = msg_spec.code
        elif llm_res.specialty_query:
            # A branch name returned inside `specialty` is an LLM slot confusion, never a specialty
            if (
                DirectoryMatcher.match_branch(llm_res.specialty_query, snapshot.branches) is not None
                and DirectoryMatcher.match_specialization(
                    llm_res.specialty_query, snapshot.specializations
                )
                is None
            ) or normalize_entity_text(llm_res.specialty_query) == normalize_entity_text(message):
                llm_res.specialty_query = None
        if len(msg_docs) == 1:
            llm_res.doctor_query = msg_docs[0].name_en
        elif len(msg_docs) > 1:
            llm_narrowed = (
                DirectoryMatcher.find_matching_doctors(llm_res.doctor_query, msg_docs)
                if llm_res.doctor_query
                else []
            )
            llm_res.doctor_query = (
                llm_narrowed[0].name_en
                if len(llm_narrowed) == 1
                else normalize_entity_text(message)
            )

        if (
            llm_res.intent == IntentType.BOOK_APPOINTMENT
            and llm_res.doctor_query
            and DirectoryMatcher.find_matching_doctors(llm_res.doctor_query, snapshot.doctors)
        ):
            norm_msg = normalize_entity_text(message)
            if msg_spec is None and (
                not llm_res.specialty_query
                or normalize_entity_text(llm_res.specialty_query) not in norm_msg
            ):
                llm_res.specialty_query = None
            if msg_branch is None and (
                not llm_res.branch_query
                or normalize_entity_text(llm_res.branch_query) not in norm_msg
            ):
                llm_res.branch_query = None

        # Anti-hallucination unknown-entity guard:
        # If deterministic matcher found NO DB match in the message, yet the message explicitly
        # states a branch/doctor/specialty phrase, reject any unrelated DB coercion from LLM
        # and preserve the explicit phrase so the controller reports *_not_found.
        if msg_branch is None:
            unknown_branch = IntentRouter._extract_explicit_branch_phrase(message)
            if unknown_branch and (
                llm_res.branch_query is None
                or DirectoryMatcher.match_branch(llm_res.branch_query, snapshot.branches) is not None
            ):
                llm_res.branch_query = unknown_branch

        if not msg_docs and llm_res.intent == IntentType.BOOK_APPOINTMENT:
            unknown_doctor = IntentRouter._extract_explicit_doctor_phrase(message, snapshot)
            if unknown_doctor and (
                llm_res.doctor_query is None
                or bool(DirectoryMatcher.find_matching_doctors(llm_res.doctor_query, snapshot.doctors))
            ):
                llm_res.doctor_query = unknown_doctor

        if (
            msg_spec is None
            and llm_res.intent in (IntentType.LIST_DOCTORS, IntentType.LIST_SPECIALIZATIONS)
        ):
            unknown_spec = IntentRouter._extract_explicit_specialty_phrase(message, snapshot)
            if unknown_spec and (
                llm_res.specialty_query is None
                or DirectoryMatcher.match_specialization(
                    llm_res.specialty_query, snapshot.specializations
                )
                is not None
            ):
                llm_res.specialty_query = unknown_spec

        return llm_res

    @staticmethod
    def _extract_explicit_branch_phrase(message: str) -> Optional[str]:
        generic_tokens = {
            "which", "any", "every", "each", "all", "this", "that", "your", "our",
            "the", "hospital", "medical", "closest", "nearest", "available",
            "ايه", "إيه", "اي", "أي", "كل", "جميع", "المستشفى", "المتاح", "المتاحه", "المتاحة",
        }
        en_m = re.search(
            r"\b(?:at|in|from)\s+(?:the\s+)?([A-Za-z][A-Za-z\s-]{1,30}?)\s+branch\b",
            message,
            flags=re.IGNORECASE,
        )
        if en_m:
            cand = en_m.group(1).strip()
            if cand and normalize_entity_text(cand) not in generic_tokens:
                return cand
        ar_m = re.search(
            r"(?:في|بـ?)?\s*فرع\s+([\u0621-\u064A\s]{2,30}?)(?:\s*[؟?!.]|\s+(?:ايه|إيه|من|عندكم|متاح|المتاح[ةه])|$)",
            message,
        )
        if ar_m:
            cand = ar_m.group(1).strip()
            if cand and normalize_entity_text(cand) not in generic_tokens:
                return cand
        return None

    @staticmethod
    def _extract_explicit_doctor_phrase(
        message: str, snapshot: DirectorySnapshot
    ) -> Optional[str]:
        generic_tokens = {
            "who", "any", "which", "good", "best", "available", "specialist", "doctor",
            "مين", "اي", "أي", "كويس", "شاطر", "ممتاز", "متاح", "موجود", "تخصص",
        }
        en_m = re.search(
            r"\b(?:dr\.?|doctor)\s+([A-Za-z][A-Za-z'-]*(?:\s+[A-Za-z][A-Za-z'-]*)?)\b",
            message,
            flags=re.IGNORECASE,
        )
        if en_m:
            raw_tokens = en_m.group(1).split()
            stop_after = {"in", "at", "from", "for", "with", "on", "to", "branch", "please"}
            kept = []
            for tok in raw_tokens:
                if tok.lower() in stop_after:
                    break
                kept.append(tok)
            cand = " ".join(kept).strip()
            if (
                cand
                and normalize_entity_text(cand) not in generic_tokens
                and DirectoryMatcher.match_specialization(cand, snapshot.specializations) is None
                and DirectoryMatcher.match_branch(cand, snapshot.branches) is None
            ):
                return f"Dr. {cand}"

        ar_m = re.search(
            r"(?:د\.|دكتور[ةه]?)\s+([\u0621-\u064A]+(?:\s+[\u0621-\u064A]+)?)",
            message,
        )
        if ar_m:
            raw_tokens = ar_m.group(1).split()
            stop_after = {"في", "ب", "من", "عن", "فرع", "تخصص", "ممكن", "عندكم", "متاح"}
            kept = []
            for tok in raw_tokens:
                if normalize_entity_text(tok) in stop_after:
                    break
                kept.append(tok)
            cand = " ".join(kept).strip()
            if (
                cand
                and normalize_entity_text(cand) not in generic_tokens
                and DirectoryMatcher.match_specialization(cand, snapshot.specializations) is None
                and DirectoryMatcher.match_branch(cand, snapshot.branches) is None
            ):
                return f"د. {cand}"
        return None

    @staticmethod
    def _extract_explicit_specialty_phrase(
        message: str, snapshot: DirectorySnapshot
    ) -> Optional[str]:
        generic_tokens = {
            "the", "all", "any", "your", "our", "hospital", "medical", "available",
            "المستشفى", "الفرع", "الكل", "جميع", "هنا", "عندكم", "متاح", "متاحه", "متاحة",
            "متاحين", "موجودين", "المتاح", "المتاحه", "المتاحة", "المتاحين", "الموجود",
            "الموجوده", "الموجودة", "الموجودين", "ايه", "إيه", "اي", "أي", "مين",
        }
        ar_m = re.search(
            r"(?:دكاتر[ةه]|أطباء|اطباء|الاطباء|تخصص|عياد[ةه])\s+([\u0621-\u064A\s]{2,35}?)(?:\s+(?:في|بـ?|فرع|الموجود|المتاح)|[؟?!.]|$)",
            message,
        )
        if ar_m:
            cand = ar_m.group(1).strip()
            norm_cand = normalize_entity_text(cand)
            if (
                cand
                and norm_cand not in generic_tokens
                and DirectoryMatcher.match_branch(cand, snapshot.branches) is None
            ):
                return cand
        en_m = re.search(
            r"\b([A-Za-z][A-Za-z\s/-]{2,30}?)\s+(?:doctors?|physicians?|specialists?|department|clinic)\b",
            message,
            flags=re.IGNORECASE,
        )
        if en_m:
            cand = en_m.group(1).strip()
            norm_cand = normalize_entity_text(cand)
            if (
                cand
                and norm_cand not in generic_tokens
                and DirectoryMatcher.match_branch(cand, snapshot.branches) is None
            ):
                return cand
        return None

    def _deterministic_fallback(
        self,
        message: str,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        lang: str,
    ) -> RouterResult:
        matched_branch = DirectoryMatcher.match_branch(message, snapshot.branches)
        matched_spec = DirectoryMatcher.match_specialization(message, snapshot.specializations)
        matched_docs = DirectoryMatcher.find_matching_doctors(message, snapshot.doctors)

        branch_q = matched_branch.code if matched_branch else self._extract_explicit_branch_phrase(message)
        spec_q = matched_spec.code if matched_spec else None
        doc_q: Optional[str] = None
        if matched_docs:
            doc_q = matched_docs[0].name_en if len(matched_docs) == 1 else normalize_entity_text(message)

        if _FALLBACK_PAST_BOOKINGS_RE.search(message):
            intent = IntentType.LIST_BOOKINGS
        elif _FALLBACK_BOOKING_RE.search(message) or (
            slots.get("booking_state") == "collecting"
            and (matched_branch or matched_spec or matched_docs)
            and not _FALLBACK_SYMPTOM_RE.search(message)
        ):
            intent = IntentType.BOOK_APPOINTMENT
            if doc_q is None:
                doc_q = self._extract_explicit_doctor_phrase(message, snapshot)
        elif _FALLBACK_DOCTORS_RE.search(message) and not _FALLBACK_SYMPTOM_RE.search(message):
            intent = IntentType.LIST_DOCTORS
            if spec_q is None:
                spec_q = self._extract_explicit_specialty_phrase(message, snapshot)
        elif _FALLBACK_BRANCHES_RE.search(message) and not _FALLBACK_SYMPTOM_RE.search(message):
            intent = IntentType.LIST_BRANCHES
        elif _FALLBACK_SPECS_RE.search(message) and not _FALLBACK_SYMPTOM_RE.search(message):
            intent = IntentType.LIST_SPECIALIZATIONS
            if spec_q is None:
                spec_q = self._extract_explicit_specialty_phrase(message, snapshot)
        else:
            intent = IntentType.MEDICAL_QUESTION

        return RouterResult(
            intent=intent,
            language=lang,
            doctor_query=doc_q,
            specialty_query=spec_q,
            branch_query=branch_q,
            standalone_query=message,
            router_source="deterministic_fallback",
        )

    @staticmethod
    def _parse_router_json(raw: Optional[str]) -> Optional[RouterLLMOutput]:
        if not raw:
            return None
        text = raw.strip()
        if text.startswith("```"):
            text = re.sub(
                r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL
            ).strip()
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            return RouterLLMOutput.model_validate_json(match.group(0))
        except Exception:
            try:
                return RouterLLMOutput.model_validate(json.loads(match.group(0)))
            except Exception:
                return None
