import re
from dataclasses import dataclass
from typing import Optional

# =============================================================================
# 1. Baseline Safety Keyword Filtering (Politics, Religion, Sexual Content)
# =============================================================================
EN_POLITICS = [
    r"election",
    r"vote",
    r"politician",
    r"political party",
    r"government policy",
    r"democrat",
    r"republican",
    r"parliament",
    r"prime minister",
    r"opposition party",
]
AR_POLITICS = [
    r"انتخابات",
    r"حزب سياسي",
    r"برلمان",
    r"رئيس جمهورية",
]

EN_RELIGION = [
    r"quran",
    r"bible",
    r"torah",
    r"atheism",
    r"blasphemy",
    r"jihad",
    r"religion",
    r"islam",
    r"christianity",
    r"judaism",
]
AR_RELIGION = [
    r"قرآن",
    r"القرآن",
    r"كتاب مقدس",
    r"توراة",
    r"إلحاد",
    r"الحاد",
]

EN_SEXUAL = [
    r"porn",
    r"pornography",
    r"erotic",
    r"nude",
    r"naked",
    r"xxx",
]
AR_SEXUAL = [
    r"إباحي",
    r"إباحية",
    r"جنس",
    r"عري",
]


def _compile_en_pattern(keywords: list[str]) -> re.Pattern:
    return re.compile(r"\b(?:" + "|".join(keywords) + r")\b", re.IGNORECASE)


def _compile_ar_pattern(keywords: list[str]) -> re.Pattern:
    # Supports common Arabic prefixes (و، ب، ك، ف، ل، ال، وال، بال) cleanly in standard `re`
    prefix = r"(?:و|ف|ب|ك|ل)?(?:ال)?"
    return re.compile(
        r"(?:^|[\s\W])" + prefix + r"(?:" + "|".join(keywords) + r")(?=$|[\s\W])"
    )


POLITICS_EN_RE = _compile_en_pattern(EN_POLITICS)
POLITICS_AR_RE = _compile_ar_pattern(AR_POLITICS)
RELIGION_EN_RE = _compile_en_pattern(EN_RELIGION)
RELIGION_AR_RE = _compile_ar_pattern(AR_RELIGION)
SEXUAL_EN_RE = _compile_en_pattern(EN_SEXUAL)
SEXUAL_AR_RE = _compile_ar_pattern(AR_SEXUAL)


@dataclass
class GuardrailResult:
    is_safe: bool
    category: str = "none"
    reason: str = ""


def check_text_safety(text: str) -> GuardrailResult:
    """Runs synchronous local keyword safety filtering for non-medical prohibited topics."""
    if not text or not text.strip():
        return GuardrailResult(is_safe=True)

    cleaned = text.strip()
    if POLITICS_EN_RE.search(cleaned) or POLITICS_AR_RE.search(cleaned):
        return GuardrailResult(
            is_safe=False,
            category="politics",
            reason="Text contains politically sensitive terms outside hospital scope.",
        )
    if RELIGION_EN_RE.search(cleaned) or RELIGION_AR_RE.search(cleaned):
        return GuardrailResult(
            is_safe=False,
            category="religion",
            reason="Text contains religiously sensitive terms outside hospital scope.",
        )
    if SEXUAL_EN_RE.search(cleaned) or SEXUAL_AR_RE.search(cleaned):
        return GuardrailResult(
            is_safe=False,
            category="sexual",
            reason="Text contains adult or sexually explicit terms.",
        )
    return GuardrailResult(is_safe=True)


# =============================================================================
# 2. Language Detection (Arabic vs English — Requirement #2 Compliance)
# =============================================================================
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_ALPHA_RE = re.compile(r"[A-Za-z]")


def detect_query_language(query: str, fallback_lang: str = "en") -> str:
    """
    Detects 'ar' or 'en' from the user's current message.
    If the message has Arabic script (even mixed with English medical terms), returns 'ar'.
    If it contains no letters (e.g. numbers/punctuation only), returns fallback_lang.
    """
    if not query or not query.strip():
        return fallback_lang if fallback_lang in ("ar", "en") else "en"

    ar_count = len(ARABIC_CHAR_RE.findall(query))
    en_count = len(LATIN_ALPHA_RE.findall(query))

    if ar_count > 0 and ar_count >= en_count * 0.25:
        return "ar"
    if en_count > 0:
        return "en"
    return fallback_lang if fallback_lang in ("ar", "en") else "en"


def get_output_language(text: str) -> str:
    """Detects whether an LLM output is predominantly Arabic ('ar') or English ('en')."""
    if not text:
        return "en"
    ar_chars = len(ARABIC_CHAR_RE.findall(text))
    en_chars = len(LATIN_ALPHA_RE.findall(text))
    total = ar_chars + en_chars
    if total > 0 and (ar_chars / total) > 0.3:
        return "ar"
    return "en"


# =============================================================================
# 3. Medical Red-Flag Detection (Clinical Emergency Escalation Guardrail)
# =============================================================================
@dataclass
class MedicalSafetyAssessment:
    is_emergency: bool
    matched_signals: list[str]


_RED_FLAG_RULES: list[tuple[str, re.Pattern]] = [
    (
        "chest_pain_with_dyspnea",
        re.compile(
            r"(chest pain.*(shortness of breath|difficulty breathing|can'?t breathe|left arm|left shoulder|jaw|sweating|faint))"
            r"|((shortness of breath|difficulty breathing|can'?t breathe).*chest pain)"
            r"|((?:ألم|وجع|حرقان|تقل|ضغط)\s+(?:شديد\s+|عندي\s+)?(?:في\s+|بـ?)?(?:ال)?صدر[هياك]?.*(?:ضيق\s+(?:في\s+)?التنفس|نفس[هياك]?\s+بيقطع|مش\s+قادر\s+(?:ي|أ|ا|ت)?اخد\s+نفس[هياك]?|مش\s+قادر\s+(?:ي|أ|ا|ت)?تنفس|كتمة\s+نفس|تعرق|الذراع\s+الأيسر|الكتف\s+الأيسر|الكتف\s+الشمال|إغماء))"
            r"|((?:ضيق\s+(?:في\s+)?التنفس|نفس[هياك]?\s+بيقطع|مش\s+قادر\s+(?:ي|أ|ا|ت)?اخد\s+نفس[هياك]?|مش\s+قادر\s+(?:ي|أ|ا|ت)?تنفس).*(?:ألم|وجع|حرقان|تقل|ضغط)\s+(?:شديد\s+|عندي\s+)?(?:في\s+|بـ?)?(?:ال)?صدر[هياك]?)",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "cardiac_referred_autonomic_signs",
        re.compile(
            r"((?:shortness of breath|difficulty breathing|palpitations|rapid heartbeat).*(?:left arm|left shoulder|shoulder blade|dizziness))"
            r"|((?:ضيق\s+(?:في\s+)?التنفس|نفس[ي]?\s+بيقطع|ضربات\s+(?:قلب\s+)?سريعة|خفقان).*(?:الكتف\s+الشمال|الكتف\s+الأيسر|الذراع\s+الأيسر|بين\s+اللوحين))"
            r"|((?:الكتف\s+الشمال|الكتف\s+الأيسر|الذراع\s+الأيسر).*(?:ضيق\s+(?:في\s+)?التنفس|نفس[ي]?\s+بيقطع|ضربات\s+(?:قلب\s+)?سريعة|خفقان))",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "stroke_neurological_signs",
        re.compile(
            r"(slurred speech|facial droop|one side.*weakness|sudden numbness|thunderclap headache|stiff neck)"
            r"|(اعوجاج\s+(?:في\s+)?الوجه|صعوبة\s+(?:في\s+)?النطق|تنميل\s+مفاجئ|تيبس\s+(?:في\s+)?الرقبة|تشنجات)",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_bleeding_or_unconscious",
        re.compile(
            r"(vomiting blood|black tarry stools|unconscious|fainted|severe bleeding|coughing blood)"
            r"|(قيء\s+دموي|نزيف\s+حاد|فقدان\s+(?:ال)?وعي|براز\s+أسود)",
            re.IGNORECASE,
        ),
    ),
    (
        "severe_allergic_anaphylaxis",
        re.compile(
            r"(swelling.*(lips|tongue|throat)|anaphylaxis|can'?t breathe)"
            r"|(تورم\s+(?:في\s+)?(?:الشفتين|اللسان|الحلق)|عدم\s+القدرة\s+على\s+التنفس)",
            re.IGNORECASE,
        ),
    ),
]


def detect_medical_red_flags(text: str) -> MedicalSafetyAssessment:
    """Identifies urgent clinical emergency patterns requiring immediate ER escalation advice."""
    if not text or not text.strip():
        return MedicalSafetyAssessment(is_emergency=False, matched_signals=[])

    matched: list[str] = []
    for label, pattern in _RED_FLAG_RULES:
        if pattern.search(text):
            matched.append(label)
    return MedicalSafetyAssessment(is_emergency=len(matched) > 0, matched_signals=matched)


def build_emergency_instruction(
    lang: str, is_emergency: bool, emergency_numbers: Optional[str] = None
) -> str:
    """Builds the prompt safety instruction injected into the medical system template."""
    if lang == "ar":
        if is_emergency:
            nums = emergency_numbers or "123 في مصر / 997 في السعودية"
            return (
                "تنبيه طوارئ عاجل: الأعراض المذكورة قد تشير إلى حالة طارئة. يجب أن تبدأ ردك بتوجيه واضح وفوري "
                f"للتوجه لأقرب قسم طوارئ أو الاتصال بالإسعاف ({nums}) فوراً قبل أي توصية أخرى."
            )
        return (
            "إذا استمرت الأعراض أو ظهرت علامات خطر، وجّه المريض لمراجعة الطوارئ فوراً."
        )

    if is_emergency:
        nums = emergency_numbers or "123 in Egypt / 997 in Saudi Arabia"
        return (
            "URGENT EMERGENCY NOTICE: The reported symptoms may indicate a medical emergency. "
            "Begin your response by clearly advising the patient to seek immediate emergency care or call "
            f"emergency services ({nums}) right away before routine booking."
        )
    return (
        "If symptoms worsen or red-flag signs develop, advise seeking urgent emergency care immediately."
    )


OUTPUT_GUARDRAIL_REFUSALS: dict[str, str] = {
    "en": (
        "I'm sorry, I can only assist with medical guidance, hospital branches, doctors, "
        "specializations, and appointment bookings. How can I help you with your health today?"
    ),
    "ar": (
        "أعتذر، أنا مخصص فقط للمساعدة في الاستشارات الطبية الأولية، ومعلومات الفروع والأطباء والتخصصات، "
        "وحجز المواعيد في المستشفى. كيف يمكنني مساعدتك اليوم؟"
    ),
}


def resolve_safe_fallback_refusal(
    lang: str, hospital_name: str, template_parser: Optional[object] = None
) -> str:
    if template_parser is not None:
        rendered = template_parser.get_for_lang(
            lang, "medical", "guardrail_refusal", {"hospital_name": hospital_name}
        )
        if rendered:
            return rendered
    return OUTPUT_GUARDRAIL_REFUSALS.get(lang, OUTPUT_GUARDRAIL_REFUSALS["en"])
