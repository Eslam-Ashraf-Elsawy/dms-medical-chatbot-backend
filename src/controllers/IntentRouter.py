import json
import logging
import re
from datetime import date as dt_date
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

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
    user_location_query: Optional[str] = None
    user_lat: Optional[float] = None
    user_lon: Optional[float] = None
    user_country: Optional[str] = None
    wants_nearest: bool = False
    patient_name: Optional[str] = None
    patient_phone: Optional[str] = None
    patient_age: Optional[int] = None
    patient_location: Optional[str] = None
    visit_type: Optional[str] = None
    preferred_day: Optional[str] = None
    preferred_date: Optional[str] = None
    patient_note: Optional[str] = None
    standalone_query: Optional[str] = None

    @field_validator(
        "doctor_name",
        "specialty",
        "branch",
        "user_location_query",
        "user_country",
        "patient_name",
        "patient_phone",
        "patient_location",
        "visit_type",
        "preferred_day",
        "preferred_date",
        "patient_note",
        "standalone_query",
        mode="before",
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
    user_location_query: Optional[str] = None
    user_lat: Optional[float] = None
    user_lon: Optional[float] = None
    user_country: Optional[str] = None
    wants_nearest: bool = False
    patient_name: Optional[str] = None
    patient_phone: Optional[str] = None
    patient_age: Optional[int] = None
    patient_location: Optional[str] = None
    visit_type: Optional[str] = None
    preferred_day: Optional[str] = None
    preferred_date: Optional[str] = None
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
    r"(?:\b(?:my\s+bookings?|my\s+appointments?|what\s+did\s+i\s+book|review.*book|"
    r"(?:edit|change|modify|reschedule|cancel)\s+(?:my\s+|the\s+)?(?:booking|appointment)s?)\b|"
    r"(?:حجزت\s+(?:ايه|إيه|مين|مع\s+مين)|حجوزات[ي]?|مواعيد[ي]?|نراجع.*حجز|"
    r"(?:تعديل|أعدل|تغيير|أغير|إلغاء|ألغي|الغاء|الغي)\s+(?:في\s+)?(?:ال)?(?:حجز|موعد|ميعاد)))",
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
    r"(?:دكاتر[ةه]|الدكاتر[ةه]|الدكتر[ةه]|أطباء|الاطباء|الأطباء|طبيب|الدكتور[ةه]?|دكتور[ةه]?))",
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
    r"كح[ةه]|سعال|رشح|برد|زكام|عطس|سيلان|تكسير|حرقان|دوخ[ةه]|طفح|نزيف|ترجيع|غثيان|"
    r"ضيق\s+(?:ال)?ت?نفس|أعراض|اعراض|تعبان|مريض|حساسية|التهاب|احتقان|مغص|اسهال|إسهال|"
    r"ركب[ةه]|ركبتي)(?![\u0621-\u064A]))",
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
        fallback_lang: Optional[str] = None,
    ) -> RouterResult:
        slots = slots or {}
        cleaned = (message or "").strip()
        lang = detect_query_language(
            cleaned, fallback_lang=fallback_lang or self.app_settings.DEFAULT_LANG
        )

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
        branches_list = ", ".join(
            f"{b.code} ({b.name_en} / {b.name_ar}"
            + (
                f" [{b.country_en} / {b.country_ar}]"
                if getattr(b, "country_en", None) or getattr(b, "country_ar", None)
                else ""
            )
            + ")"
            for b in snapshot.branches
        )
        specs_list = ", ".join(
            f"{s.code} ({s.name_en} / {s.name_ar})" for s in snapshot.specializations
        )
        doctors_list = ", ".join(
            f"{d.name_en} / {d.name_ar} [{d.specialization.code if d.specialization else ''} @ {d.branch.code if d.branch else ''}]"
            for d in snapshot.doctors
        )

        recent_history = list(history)[-6:]
        history_text = "\n".join(f"- {m.get('role')}: {m.get('content')}" for m in recent_history)

        doc_by_code = {d.code: d for d in snapshot.doctors}

        def _describe_doc_codes(codes: Any) -> List[Dict[str, str]]:
            items: List[Dict[str, str]] = []
            for c in codes or []:
                doc = doc_by_code.get(c)
                if doc is not None:
                    items.append(
                        {
                            "code": doc.code,
                            "name_en": doc.name_en,
                            "name_ar": doc.name_ar,
                            "specialty": doc.specialization.code if doc.specialization else "",
                            "branch": doc.branch.code if doc.branch else "",
                        }
                    )
            return items

        last_viewed_codes = list(slots.get("last_viewed_doctor_codes") or [])
        if (
            slots.get("last_viewed_doctor_code")
            and slots.get("last_viewed_doctor_code") not in last_viewed_codes
        ):
            last_viewed_codes.insert(0, slots["last_viewed_doctor_code"])

        state_view = {
            "booking_state": slots.get("booking_state", "idle"),
            "bookings_count_in_session": bookings_count,
            "active_country": slots.get("active_country"),
            "user_location": slots.get("user_location_query"),
            "nearest_branch": slots.get("nearest_branch_code"),
            "collecting_branch": slots.get("branch_code"),
            "collecting_specialty": slots.get("specialty_code"),
            "collecting_doctor": slots.get("doctor_code"),
            "suggested_specialty_from_medical": slots.get("suggested_specialty_code"),
            "suggested_specialties_from_medical": slots.get("suggested_specialty_codes") or [],
            "suggested_doctors_from_medical": _describe_doc_codes(
                slots.get("suggested_doctor_codes")
            ),
            "last_viewed_branch": slots.get("last_viewed_branch"),
            "last_viewed_specialty": slots.get("last_viewed_specialty"),
            "last_viewed_doctors": _describe_doc_codes(last_viewed_codes),
        }

        system_prompt = (
            "<role>\n"
            "You are an enterprise bilingual (Arabic — including Egyptian & Gulf dialects — and English) medical assistant orchestrator.\n"
            "Your job is to classify the user's LATEST message into the single most accurate intent/tool, extract structured slots, and resolve conversational coreferences using the Dialogue Belief State (`<session_state>`) and recent turns.\n"
            "</role>\n\n"
            "<clarify_vs_execute>\n"
            "Follow the enterprise Clarify-Before-Execute principle:\n"
            '- CLARIFY / RECOMMEND CONVERSATIONALLY (`intent: "greeting_or_other"`): Choose this when:\n'
            '  (a) the user asks an evaluative, reassuring, or clarifying follow-up about an earlier recommendation, branch distance, or specific doctor (e.g., "يعني تقصد أفرع أقرب ومين دكتور ماجد ده؟", "هو دكتور ماجد ده كويس؟", "Is Dr. Majed experienced?"), OR\n'
            '  (b) the user asks for a doctor recommendation ("عايز أحجز مع دكتور بس يا ريت ترشحلي حد", "recommend a doctor before booking") WITHOUT naming any doctor/branch AND `<session_state>` has NO `collecting_branch`, NO `nearest_branch`, and NO `active_country` yet — so we ask warmly where they are located first instead of dumping a raw 6-branch form, OR\n'
            '  (c) capability/limit questions or hesitation without asking for cards/forms.\n'
            '- EXECUTE STRUCTURED ACTION (`list_*` or `book_appointment`): Choose an action tool when the user explicitly requests directory lookup, clearly confirms/initiates a standard booking ("أريد حجز موعد", "I want to book an appointment", "Book Cairo branch"), OR asks to recommend/book when `nearest_branch` / `collecting_branch` / `doctor_name` IS already known in the message or `<session_state>`.\n'
            "</clarify_vs_execute>\n\n"
            "<tools>\n"
            '1. "medical_question": Symptoms, clinical conditions, home care, pre-visit prep, or implicit clinical follow-ups (e.g., "طب لو مخفش أعمل إيه؟", "Is it contagious?").\n'
            '2. "book_appointment": User initiates, selects, or confirms a booking — resolve implied doctor/specialty/branch/country from `suggested_doctors_from_medical`, `last_viewed_doctors`, `suggested_specialty_from_medical`, or `active_country` in `<session_state>` when confirming pronouns like "معاه / معها / with him / yes book". Never use this for editing/cancelling existing bookings.\n'
            '3. "list_bookings": Review, inspect, edit, reschedule, or cancel existing bookings in this session ("عايز أراجع حجوزاتي", "أعدل الحجز", "ألغي الحجز").\n'
            '4. "list_doctors": Explicitly asks to list/browse doctors by specialty/branch, checks if a specific doctor exists ("هل الدكتور X موجود؟", "Do you have cardiology doctors?"), or corrects a prior doctor query without asking for conversational advice.\n'
            '5. "list_specializations": Explicitly asks WHAT medical specialties/departments/clinics are offered (never for location/nearest queries).\n'
            '6. "list_branches": Asks WHERE branches are located, whether branches exist in a city/country, OR which branch is NEAREST to an unlisted city/area (set `wants_nearest: true`, `branch: null`, `user_location_query`, `user_lat`, `user_lon`, `user_country`).\n'
            '7. "greeting_or_other": Greetings, thanks, off-topic chat, capability/limit questions, conversational recall, OR evaluative/clarifying questions about a previously suggested doctor/branch (e.g., "مين دكتور ماجد ده وهل هو شاطر وأقرب؟").\n'
            "</tools>\n\n"
            "<verified_directory>\n"
            f"<branches>{branches_list}</branches>\n"
            f"<specializations>{specs_list}</specializations>\n"
            f"<doctors>{doctors_list}</doctors>\n"
            "</verified_directory>\n\n"
            "<session_state>\n"
            f"{json.dumps(state_view, ensure_ascii=False)}\n"
            "</session_state>\n"
            + (f"\n<conversation_summary>\n{summary}\n</conversation_summary>\n" if summary else "")
            + (f"\n<conversation_history>\n{history_text}\n</conversation_history>\n" if history_text else "")
            + "\n<grounding_rules>\n"
            '- Output JSON null (NEVER the string "null" or "none") whenever a slot is absent.\n'
            "- Canonicalize verified DB entities to their DB code (branches, specializations) or exact `name_en` (doctors).\n"
            '- COREFERENCE & NEGATION RULES:\n'
            '  • When the user confirms by pronoun ("احجزلي معاه", "الدكتور ده", "with him"), resolve `doctor_name` / `specialty` / `branch` from `<session_state>`. NEVER copy adjectives/demonstratives like "هذا منيح" into `doctor_name`.\n'
            '  • NEGATED / REJECTED ENTITIES: NEVER extract a branch, specialty, or doctor that the user is rejecting, questioning skeptically, or ruling out (e.g. "مش عايز إسكندرية", "اللي هيوديني إسكندرية؟", "مش عايز مخ وأعصاب"). Leave `branch`/`specialty` null (or use only the affirmatively chosen entity).\n'
            '- CLOSED-WORLD NEGATIVE RULE: If the user asks whether an unlisted city/specialty/doctor exists (e.g. "هل ليكم فرع في طنطا؟", "عندكم طب الأسنان؟", "Dr. Strange"), extract that exact OOV string in `branch`/`specialty`/`doctor_name` (`wants_nearest: false`). Conversely, if asking for the *nearest* branch to an unlisted city (e.g. "أنا في الباحة إيه أقرب فرع ليا؟"), set `wants_nearest: true`, `branch: null`, `user_location_query`, `user_lat`, `user_lon`, `user_country`. NEVER coerce or substitute an unlisted entity into an unrelated DB entry.\n'
            '- GLOBAL GEO-RESOLUTION RULE: Whenever the user mentions their city, district, or neighborhood in ANY intent (including `medical_question`, `book_appointment`, `list_doctors`, or `list_branches` — e.g. "أنا قاعد في المرج", "مسطرد", "حلمية الزيتون", "الباحة", "طنطا", "أبها"), ALWAYS populate `user_location_query`, your best WGS84 `user_lat`, `user_lon`, and `user_country` (even when `branch` is null), UNLESS the user is rejecting/negating that place.\n'
            "- NEVER put a YYYY-MM-DD date inside `preferred_day` (put ISO dates in `preferred_date` and English weekday names in `preferred_day`).\n"
            '- If `booking_state` is "idle" and the user names a specific doctor WITHOUT naming a branch or specialty in their latest message, leave `specialty` and `branch` null.\n'
            "- For `medical_question`, strip booking/location chatter and rewrite `standalone_query` cleanly in clinical symptom terms preserving all mentioned symptoms and recent clinical context.\n"
            "</grounding_rules>\n\n"
            "<output_schema>\n"
            "Output ONLY valid JSON matching:\n"
            '{"intent": "...", "doctor_name": string|null, "specialty": string|null, '
            '"branch": string|null, "wants_nearest": boolean, "user_location_query": string|null, '
            '"user_lat": number|null, "user_lon": number|null, "user_country": string|null, '
            '"patient_name": string|null, "patient_phone": string|null, '
            '"patient_age": integer|null, "patient_location": string|null, '
            '"visit_type": "first_visit"|"follow_up"|"consultation"|null, '
            '"preferred_day": "Saturday"|"Sunday"|"Monday"|"Tuesday"|"Wednesday"|"Thursday"|"Friday"|null, '
            '"preferred_date": "YYYY-MM-DD"|null, "patient_note": string|null, "standalone_query": string}\n'
            "Examples:\n"
            '- User: "Where are your hospital clinics located?" -> {"intent": "list_branches", "branch": null, "wants_nearest": false, "standalone_query": "Where are your hospital clinics located?"}\n'
            '- User: "أنا في الباحة إيه أقرب فرع ليا؟" -> {"intent": "list_branches", "branch": null, "wants_nearest": true, "user_location_query": "الباحة", "user_lat": 20.0129, "user_lon": 41.4677, "user_country": "Saudi Arabia", "standalone_query": "أقرب فرع لمدينة الباحة في السعودية"}\n'
            '- User: "أنا قاعد في المرج وعندي حموضة ووجع في بطني" -> {"intent": "medical_question", "branch": null, "wants_nearest": false, "user_location_query": "المرج، القاهرة", "user_lat": 30.1525, "user_lon": 31.3396, "user_country": "Egypt", "standalone_query": "ألم في البطن وحموضة"}\n'
            '- User (when nearest_branch and active_country are both null): "طب أنا عايز أحجز مع دكتور بس يا ريت ترشح لي حد" -> {"intent": "greeting_or_other", "branch": null, "doctor_name": null, "wants_nearest": false, "standalone_query": "طلب ترشيح طبيب قبل الحجز بدون تحديد موقع"}\n'
            '- User (after Dr. Majed Al-Subaie was suggested): "يعني أنت تقصد أفرع أقرب ومين دكتور ماجد ده وهل هو شاطر؟" -> {"intent": "greeting_or_other", "doctor_name": "Dr. Majed Al-Subaie", "branch": null, "wants_nearest": false, "standalone_query": "توضيح عن د. ماجد السبيعي ومدى قرب الفرع"}\n'
            '- User (after clarification): "طالما انت شايف ان الدكتور هذا منيح مافيش مشكلة احجزلي معاه" -> {"intent": "book_appointment", "doctor_name": "Dr. Majed Al-Subaie", "specialty": null, "branch": null, "wants_nearest": false, "standalone_query": "حجز موعد مع د. ماجد السبيعي"}\n'
            '- User (rejecting Alexandria, choosing Dr. Omar): "خليني مع دكتور عمر فاروق لأن أنا في المرج اللي هيوديني إسكندرية؟" -> {"intent": "book_appointment", "doctor_name": "Dr. Omar Farouk", "specialty": null, "branch": null, "wants_nearest": false, "standalone_query": "حجز موعد مع د. عمر فاروق"}\n'
            '- User: "عندكم قسم المسالك البولية في القاهرة؟" -> {"intent": "list_doctors", "specialty": "المسالك البولية", "branch": "cairo", "wants_nearest": false, "standalone_query": "عندكم قسم المسالك البولية في القاهرة؟"}\n'
            "</output_schema>"
        )

        usage: Dict[str, Any] = {}
        try:
            raw = self.generation_client.generate_text(
                prompt=f"<user_message>\n{message}\n</user_message>",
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
            user_location_query=parsed.user_location_query or None,
            user_lat=parsed.user_lat,
            user_lon=parsed.user_lon,
            user_country=parsed.user_country or None,
            wants_nearest=bool(parsed.wants_nearest),
            patient_name=parsed.patient_name or None,
            patient_phone=parsed.patient_phone or None,
            patient_age=parsed.patient_age,
            patient_location=parsed.patient_location or None,
            visit_type=parsed.visit_type or None,
            preferred_day=parsed.preferred_day or None,
            preferred_date=parsed.preferred_date or None,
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
        Pure data canonicalization of LLM-extracted slots (never alters LLM intent and never
        overrides semantic slots via raw-text keyword matching, preserving negation/contrast).
        - Normalizes verified DB branch/specialty/doctor names emitted by the LLM to canonical codes.
        - Guards against structural noise (full-sentence slot echo, branch-in-specialty, stale history carry-over).
        """
        if llm_res.branch_query:
            matched_llm_branch = DirectoryMatcher.match_branch(
                llm_res.branch_query, snapshot.branches
            )
            llm_country_branches = DirectoryMatcher.find_matching_branches(
                llm_res.branch_query, snapshot.branches
            )
            msg_branches = DirectoryMatcher.find_matching_branches(message, snapshot.branches)
            norm_b = normalize_entity_text(llm_res.branch_query)
            if (
                norm_b == normalize_entity_text(message)
                or len(llm_res.branch_query.split()) > 4
                or "?" in llm_res.branch_query
                or "؟" in llm_res.branch_query
                or (
                    llm_res.intent == IntentType.LIST_BRANCHES
                    and matched_llm_branch is not None
                    and len(llm_country_branches) <= 1
                    and not msg_branches
                )
            ):
                llm_res.branch_query = None
            elif matched_llm_branch is not None:
                llm_res.branch_query = matched_llm_branch.code

        if llm_res.specialty_query:
            matched_llm_spec = DirectoryMatcher.match_specialization(
                llm_res.specialty_query, snapshot.specializations
            )
            if matched_llm_spec is not None:
                llm_res.specialty_query = matched_llm_spec.code
            # A branch name returned inside `specialty` is an LLM slot confusion, never a specialty
            elif (
                DirectoryMatcher.match_branch(llm_res.specialty_query, snapshot.branches)
                is not None
                or normalize_entity_text(llm_res.specialty_query) == normalize_entity_text(message)
            ):
                llm_res.specialty_query = None

        if llm_res.doctor_query:
            matched_llm_docs = DirectoryMatcher.find_matching_doctors(
                llm_res.doctor_query, snapshot.doctors
            )
            if len(matched_llm_docs) == 1:
                llm_res.doctor_query = matched_llm_docs[0].name_en

        if (
            llm_res.intent == IntentType.BOOK_APPOINTMENT
            and llm_res.doctor_query
            and DirectoryMatcher.find_matching_doctors(llm_res.doctor_query, snapshot.doctors)
        ):
            if llm_res.specialty_query:
                matched_s = DirectoryMatcher.filter_by_code(
                    snapshot.specializations, llm_res.specialty_query
                )
                if matched_s is not None and DirectoryMatcher.match_specialization(
                    message, [matched_s]
                ) is None:
                    llm_res.specialty_query = None
            if llm_res.branch_query:
                matched_b = DirectoryMatcher.filter_by_code(snapshot.branches, llm_res.branch_query)
                if matched_b is not None and DirectoryMatcher.match_branch(message, [matched_b]) is None:
                    llm_res.branch_query = None

        p_name, p_phone, p_day, p_age, p_loc, p_visit, p_date = (
            IntentRouter._extract_patient_booking_details(message)
        )
        if not llm_res.patient_name and p_name:
            llm_res.patient_name = p_name
        if not llm_res.patient_phone and p_phone:
            llm_res.patient_phone = p_phone
        if llm_res.patient_age is None and p_age is not None:
            llm_res.patient_age = p_age
        if not llm_res.patient_location and p_loc:
            llm_res.patient_location = p_loc
        if not llm_res.visit_type and p_visit:
            llm_res.visit_type = p_visit
        if not llm_res.preferred_date and p_date:
            llm_res.preferred_date = p_date

        llm_res.preferred_day = IntentRouter._normalize_preferred_day(
            llm_res.preferred_day, p_day, llm_res.preferred_date
        )

        return llm_res

    @staticmethod
    def _normalize_preferred_day(
        llm_day: Optional[str],
        extracted_day: Optional[str],
        preferred_date: Optional[str],
    ) -> Optional[str]:
        """Ensure preferred_day is always a canonical English weekday name, never an ISO date."""
        day_map = {
            "saturday": "Saturday",
            "sunday": "Sunday",
            "monday": "Monday",
            "tuesday": "Tuesday",
            "wednesday": "Wednesday",
            "thursday": "Thursday",
            "friday": "Friday",
            "السبت": "Saturday",
            "الاحد": "Sunday",
            "الأحد": "Sunday",
            "الاثنين": "Monday",
            "الإثنين": "Monday",
            "الثلاثاء": "Tuesday",
            "الاربعاء": "Wednesday",
            "الأربعاء": "Wednesday",
            "الخميس": "Thursday",
            "الجمعة": "Friday",
        }
        if llm_day:
            low = llm_day.strip().lower()
            if low in day_map:
                return day_map[low]
            for token, canonical in day_map.items():
                if token in low:
                    return canonical
        if extracted_day:
            return extracted_day
        if preferred_date:
            try:
                return dt_date.fromisoformat(preferred_date.strip()).strftime("%A")
            except ValueError:
                pass
        return None

    @staticmethod
    def _extract_patient_booking_details(
        message: str,
    ) -> tuple[
        Optional[str],
        Optional[str],
        Optional[str],
        Optional[int],
        Optional[str],
        Optional[str],
        Optional[str],
    ]:
        """Extract patient phone, weekday, date, age, area, visit type, and name if labeled."""
        date_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", message)
        pref_date = date_match.group(1) if date_match else None

        phone_clean_source = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", message)
        phone_match = re.search(r"(?:\+?\d[\d\s\-]{7,15}\d)", phone_clean_source)
        phone = re.sub(r"\s+", "", phone_match.group(0)) if phone_match else None

        day_map = {
            "saturday": "Saturday",
            "sunday": "Sunday",
            "monday": "Monday",
            "tuesday": "Tuesday",
            "wednesday": "Wednesday",
            "thursday": "Thursday",
            "friday": "Friday",
            "السبت": "Saturday",
            "الاحد": "Sunday",
            "الأحد": "Sunday",
            "الاثنين": "Monday",
            "الإثنين": "Monday",
            "الثلاثاء": "Tuesday",
            "الاربعاء": "Wednesday",
            "الأربعاء": "Wednesday",
            "الخميس": "Thursday",
            "الجمعة": "Friday",
        }
        lowered = message.lower()
        day: Optional[str] = None
        for token, canonical in day_map.items():
            if token in lowered:
                day = canonical
                break

        name_match = re.search(
            r"(?:patient\s*name|name|الاسم|اسم\s*المريض)\s*[:\-]\s*([^,\n،؛]+)",
            message,
            flags=re.IGNORECASE,
        )
        name = name_match.group(1).strip() if name_match else None

        age_match = re.search(
            r"(?:age|السن|العمر)\s*[:\-]\s*(\d{1,3})",
            message,
            flags=re.IGNORECASE,
        )
        age = int(age_match.group(1)) if age_match else None

        loc_match = re.search(
            r"(?:location|area|address|المكان|العنوان|المنطقة)\s*[:\-]\s*([^,\n،؛]+)",
            message,
            flags=re.IGNORECASE,
        )
        location = loc_match.group(1).strip() if loc_match else None

        visit_type: Optional[str] = None
        if any(k in lowered for k in ("follow-up", "follow up", "متابعة")):
            visit_type = "follow_up"
        elif any(k in lowered for k in ("first visit", "new visit", "كشف جديد", "اول مرة", "أول مرة")):
            visit_type = "first_visit"
        elif any(k in lowered for k in ("consultation", "استشارة")):
            visit_type = "consultation"

        return name, phone, day, age, location, visit_type, pref_date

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
            "مين", "اي", "أي", "كويس", "شاطر", "ممتاز", "منيح", "متاح", "موجود", "تخصص",
            "هذا", "هذه", "ده", "دي", "دا", "اللي", "معاه", "معها",
            "رشحلي", "ترشحلي", "اقترحلي", "مناسب", "حد",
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
            r"(?:د\.|الدكتور[ةه]?|دكتور[ةه]?)\s+([\u0621-\u064A]+(?:\s+[\u0621-\u064A]+)?)",
            message,
        )
        if ar_m:
            raw_tokens = ar_m.group(1).split()
            stop_after = {
                "في",
                "ب",
                "من",
                "عن",
                "فرع",
                "تخصص",
                "ممكن",
                "عندكم",
                "متاح",
                "متاحة",
                "موجود",
                "موجوده",
                "موجودة",
                "هنا",
                "اسمه",
                "بس",
                "هذا",
                "هذه",
                "ده",
                "دي",
                "دا",
                "اللي",
                "منيح",
                "كويس",
                "شاطر",
                "ممتاز",
                "مافيش",
                "احجزلي",
                "رشحلي",
                "ترشحلي",
                "اقترحلي",
                "مناسب",
            }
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

        p_name, p_phone, p_day, p_age, p_loc, p_visit, p_date = self._extract_patient_booking_details(
            message
        )
        if _FALLBACK_PAST_BOOKINGS_RE.search(message):
            intent = IntentType.LIST_BOOKINGS
        elif _FALLBACK_BOOKING_RE.search(message) or (
            slots.get("booking_state") == "collecting"
            and (
                matched_branch
                or matched_spec
                or matched_docs
                or (slots.get("doctor_code") and (p_name or p_phone or p_day))
            )
            and not _FALLBACK_SYMPTOM_RE.search(message)
        ):
            intent = IntentType.BOOK_APPOINTMENT
            if doc_q is None:
                doc_q = self._extract_explicit_doctor_phrase(message, snapshot)
        elif _FALLBACK_DOCTORS_RE.search(message) and not _FALLBACK_SYMPTOM_RE.search(message):
            intent = IntentType.LIST_DOCTORS
            if spec_q is None:
                spec_q = self._extract_explicit_specialty_phrase(message, snapshot)
            if doc_q is None:
                doc_q = self._extract_explicit_doctor_phrase(message, snapshot)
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
            patient_name=p_name,
            patient_phone=p_phone,
            patient_age=p_age,
            patient_location=p_loc,
            visit_type=p_visit,
            preferred_day=p_day,
            preferred_date=p_date,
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
