import difflib
import math
import re
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

from models.db_schemes import Branch, Doctor, HospitalGroup, Specialization

_HONORIFIC_RE = re.compile(
    r"^(?:dr\.?|doctor|prof\.?|د\.?|الدكتور|الدكتورة|دكتور|دكتورة|أ\.د\.?)\s+",
    flags=re.IGNORECASE,
)
_PREFIX_RE = re.compile(r"^(?:فرع|عيادة|قسم|مستشفى|branch\s+of|branch)\s+", flags=re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s\u0621-\u064A\u0671-\u06D3]", flags=re.UNICODE)
_TATWEEL_RE = re.compile(r"\u0640")
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
_WS_RE = re.compile(r"\s+")


def normalize_entity_text(text: Optional[str]) -> str:
    """Normalize English/Arabic text for deterministic directory & slot matching."""
    if not text:
        return ""
    cleaned = _TATWEEL_RE.sub("", text.strip().lower())
    cleaned = _DIACRITICS_RE.sub("", cleaned)
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
        .replace("؟", " ")
        .replace("،", " ")
        .replace("؛", " ")
    )
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def strip_entity_prefixes(normalized: str) -> str:
    """Strip common Arabic/English honorifics and location prefixes for matching."""
    text = normalized
    for _ in range(2):
        text = _HONORIFIC_RE.sub("", text).strip()
        text = _PREFIX_RE.sub("", text).strip()
    return text


def _contains_phrase(haystack_norm: str, needle_norm: str) -> bool:
    if not haystack_norm or not needle_norm:
        return False
    pattern = rf"(?<![\w\u0621-\u064A\u0671-\u06D3]){re.escape(needle_norm)}(?![\w\u0621-\u064A\u0671-\u06D3])"
    return bool(re.search(pattern, haystack_norm))


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    r_lat1, r_lon1, r_lat2, r_lon2 = map(math.radians, (lat1, lon1, lat2, lon2))
    dlat = r_lat2 - r_lat1
    dlon = r_lon2 - r_lon1
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(r_lat1) * math.cos(r_lat2) * math.sin(dlon / 2) ** 2
    )
    return 6371.0 * 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


@dataclass
class DirectorySnapshot:
    hospital: Optional[HospitalGroup]
    branches: List[Branch]
    specializations: List[Specialization]
    doctors: List[Doctor]


class DirectoryMatcher:
    """Matches free-text queries and extracted slot strings strictly against real DB entities."""

    @staticmethod
    def _branch_terms(branch: Branch) -> List[str]:
        raw = [branch.code, branch.name_en, branch.name_ar, branch.city_en, branch.city_ar]
        raw.extend(branch.aliases_json or [])
        terms = {strip_entity_prefixes(normalize_entity_text(t)) for t in raw if t}
        terms.update({normalize_entity_text(t) for t in raw if t})
        return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)

    @staticmethod
    def _country_terms(branch: Branch) -> List[str]:
        raw: List[str] = []
        if getattr(branch, "country_en", None):
            raw.append(branch.country_en)
        if getattr(branch, "country_ar", None):
            raw.append(branch.country_ar)
        raw.extend(getattr(branch, "country_aliases_json", None) or [])
        terms = {strip_entity_prefixes(normalize_entity_text(t)) for t in raw if t}
        terms.update({normalize_entity_text(t) for t in raw if t})
        return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)

    @staticmethod
    def _spec_terms(spec: Specialization) -> List[str]:
        raw = [spec.code, spec.name_en, spec.name_ar]
        raw.extend(spec.aliases_json or [])
        terms = set()
        for t in raw:
            if not t:
                continue
            norm = normalize_entity_text(t)
            stripped = strip_entity_prefixes(norm)
            for candidate in (norm, stripped):
                if candidate:
                    terms.add(candidate)
                    if candidate.isascii() and candidate.endswith(("ist", "ian")):
                        terms.add(f"{candidate}s")
        return sorted((t for t in terms if len(t) >= 2), key=len, reverse=True)

    @staticmethod
    def _doctor_terms(doc: Doctor) -> List[str]:
        raw = [doc.code, doc.name_en, doc.name_ar]
        raw.extend(doc.aliases_json or [])
        terms = set()
        for t in raw:
            if not t:
                continue
            norm = normalize_entity_text(t)
            stripped = strip_entity_prefixes(norm)
            if norm:
                terms.add(norm)
            if stripped:
                terms.add(stripped)
        return sorted((t for t in terms if len(t) >= 3), key=len, reverse=True)

    @classmethod
    def match_branch(cls, query: Optional[str], branches: Sequence[Branch]) -> Optional[Branch]:
        norm = strip_entity_prefixes(normalize_entity_text(query))
        if not norm:
            return None

        best_branch: Optional[Branch] = None
        best_len = 0
        term_lookup: dict[str, Branch] = {}
        for branch in branches:
            for term in cls._branch_terms(branch):
                term_lookup.setdefault(term, branch)
                if norm == term:
                    return branch
                if _contains_phrase(norm, term) and len(term) > best_len:
                    best_len = len(term)
                    best_branch = branch
        if best_branch is None and len(norm.split()) <= 3:
            close = difflib.get_close_matches(norm, term_lookup.keys(), n=1, cutoff=0.82)
            if close:
                return term_lookup[close[0]]
        return best_branch

    @classmethod
    def find_matching_branches(
        cls, query: Optional[str], branches: Sequence[Branch]
    ) -> List[Branch]:
        """
        Resolve either a single specific city/branch OR all branches within a country/region
        driven strictly by Branch country metadata & aliases from the database.
        """
        single = cls.match_branch(query, branches)
        if single is not None:
            return [single]

        norm = strip_entity_prefixes(normalize_entity_text(query))
        if not norm:
            return []

        matched: List[Branch] = []
        for branch in branches:
            terms = cls._country_terms(branch)
            if any(norm == t or _contains_phrase(norm, t) for t in terms):
                matched.append(branch)
        return matched

    @classmethod
    def rank_branches_by_proximity(
        cls,
        user_lat: Optional[float],
        user_lon: Optional[float],
        branches: Sequence[Branch],
        country_hint: Optional[str] = None,
    ) -> List[Tuple[Branch, Optional[float]]]:
        """
        Rank hospital branches nearest to the user's coordinates via Haversine distance,
        prioritizing same-country branches when `country_hint` matches DB country metadata.
        """
        same_country_ids: set[int] = set()
        if country_hint:
            same_country_ids = {b.id for b in cls.find_matching_branches(country_hint, branches)}

        scored: List[Tuple[int, float, int, Branch, Optional[float]]] = []
        for idx, branch in enumerate(branches):
            b_lat = getattr(branch, "latitude", None)
            b_lon = getattr(branch, "longitude", None)
            dist: Optional[float] = None
            if (
                user_lat is not None
                and user_lon is not None
                and b_lat is not None
                and b_lon is not None
            ):
                dist = round(haversine_km(float(user_lat), float(user_lon), float(b_lat), float(b_lon)), 1)

            country_tier = 0 if (not same_country_ids or branch.id in same_country_ids) else 1
            sort_dist = dist if dist is not None else 1e9
            scored.append((country_tier, sort_dist, idx, branch, dist))

        scored.sort(key=lambda item: (item[0], item[1], item[2]))
        return [(item[3], item[4]) for item in scored]

    @classmethod
    def match_specialization(
        cls, query: Optional[str], specs: Sequence[Specialization]
    ) -> Optional[Specialization]:
        norm = strip_entity_prefixes(normalize_entity_text(query))
        if not norm:
            return None

        best_spec: Optional[Specialization] = None
        best_len = 0
        term_lookup: dict[str, Specialization] = {}
        for spec in specs:
            for term in cls._spec_terms(spec):
                term_lookup.setdefault(term, spec)
                if norm == term:
                    return spec
                if _contains_phrase(norm, term) and len(term) > best_len:
                    best_len = len(term)
                    best_spec = spec
        if best_spec is None and len(norm.split()) <= 3:
            close = difflib.get_close_matches(norm, term_lookup.keys(), n=1, cutoff=0.82)
            if close:
                return term_lookup[close[0]]
        return best_spec

    @classmethod
    def find_matching_doctors(
        cls,
        query: Optional[str],
        doctors: Sequence[Doctor],
        branch_id: Optional[int] = None,
        specialization_id: Optional[int] = None,
    ) -> List[Doctor]:
        norm = strip_entity_prefixes(normalize_entity_text(query))
        if not norm:
            return []

        pool = [
            d
            for d in doctors
            if (branch_id is None or d.branch_id == branch_id)
            and (specialization_id is None or d.specialization_id == specialization_id)
        ]

        scored: List[tuple[int, Doctor]] = []
        for doc in pool:
            best_score = 0
            for term in cls._doctor_terms(doc):
                if norm == term:
                    best_score = max(best_score, len(term) + 100)
                elif _contains_phrase(norm, term):
                    best_score = max(best_score, len(term))
            if best_score > 0:
                scored.append((best_score, doc))

        if not scored:
            return []

        max_score = max(score for score, _ in scored)
        # Keep top matches (e.g. first name matched multiple doctors identically)
        return [doc for score, doc in scored if score == max_score]

    @classmethod
    def infer_specialties_in_text(
        cls, text: Optional[str], specs: Sequence[Specialization]
    ) -> List[Specialization]:
        norm = normalize_entity_text(text)
        if not norm:
            return []
        matched_with_pos: List[tuple[int, Specialization]] = []
        for spec in specs:
            positions = []
            for term in cls._spec_terms(spec):
                m = re.search(
                    rf"(?<![\w\u0621-\u064A\u0671-\u06D3]){re.escape(term)}(?![\w\u0621-\u064A\u0671-\u06D3])",
                    norm,
                )
                if m:
                    positions.append(m.start())
            if positions:
                matched_with_pos.append((min(positions), spec))
        matched_with_pos.sort(key=lambda item: item[0])
        return [spec for _, spec in matched_with_pos]

    @staticmethod
    def filter_by_code(items: Iterable, code: Optional[str]):
        if not code:
            return None
        for item in items:
            if getattr(item, "code", None) == code:
                return item
        return None
