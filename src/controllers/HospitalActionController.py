import re
from datetime import date
from typing import Any, Dict, List, Optional, Tuple

from controllers.BaseController import BaseController
from helpers.entity_matcher import DirectoryMatcher, DirectorySnapshot
from models.db_schemes import Branch, Doctor, Specialization
from models.HospitalModel import HospitalModel

_VALID_VISIT_TYPES = frozenset({"first_visit", "follow_up", "consultation"})
_DAY_LABELS_AR: Dict[str, str] = {
    "Saturday": "السبت",
    "Sunday": "الأحد",
    "Monday": "الاثنين",
    "Tuesday": "الثلاثاء",
    "Wednesday": "الأربعاء",
    "Thursday": "الخميس",
    "Friday": "الجمعة",
}


def _validate_patient_name(name: Optional[str]) -> bool:
    if not name or not name.strip():
        return False
    cleaned = re.sub(r"\s+", " ", name.strip())
    if len(cleaned) < 5 or len(cleaned) > 100:
        return False
    if not re.match(r"^[A-Za-z\u0600-\u06FF\s'.\-]+$", cleaned):
        return False
    parts = [p for p in cleaned.split(" ") if p]
    if len(parts) < 2:
        return False
    return all(len(re.findall(r"[A-Za-z\u0621-\u064A]", part)) >= 2 for part in parts)


_ARABIC_DIGITS_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")


def _validate_egypt_or_saudi_mobile(raw: Optional[str]) -> Tuple[bool, str]:
    if not raw or not raw.strip():
        return False, ""
    ascii_raw = raw.strip().translate(_ARABIC_DIGITS_MAP)
    cleaned = re.sub(r"[\s\-().]", "", ascii_raw)
    if cleaned.startswith("00"):
        cleaned = f"+{cleaned[2:]}"
    # Normalize optional extra leading 0 after country code (+20010... / +96605...)
    if cleaned.startswith("+200") and len(cleaned) == 14:
        cleaned = f"+20{cleaned[4:]}"
    elif cleaned.startswith("+9660") and len(cleaned) == 14:
        cleaned = f"+966{cleaned[5:]}"
    if re.match(
        r"^(?:01[0125]\d{8}|\+201[0125]\d{8}|05[013456789]\d{7}|\+9665[013456789]\d{7})$",
        cleaned,
    ):
        return True, cleaned
    return False, cleaned


def _loc(en_val: str, ar_val: str, lang: str) -> str:
    return ar_val if lang == "ar" and ar_val else en_val


def _format_hospital_branch(hospital_name: str, branch_name: str, lang: str) -> str:
    if lang == "ar":
        return f"{hospital_name} - فرع {branch_name}"
    return f"{hospital_name} - {branch_name} Branch"


def _serialize_doctor(doc: Doctor, lang: str) -> Dict[str, Any]:
    spec_name = (
        _loc(doc.specialization.name_en, doc.specialization.name_ar, lang)
        if doc.specialization
        else ""
    )
    branch_name = _loc(doc.branch.name_en, doc.branch.name_ar, lang) if doc.branch else ""
    return {
        "doctor_id": doc.id,
        "code": doc.code,
        "name": _loc(doc.name_en, doc.name_ar, lang),
        "specialty": spec_name,
        "branch": branch_name,
        "available_days": doc.available_days,
    }


def _serialize_branch(branch: Branch, lang: str) -> Dict[str, Any]:
    country = (
        _loc(branch.country_en, branch.country_ar, lang)
        if getattr(branch, "country_en", None) or getattr(branch, "country_ar", None)
        else None
    )
    return {
        "branch_id": branch.id,
        "code": branch.code,
        "name": _loc(branch.name_en, branch.name_ar, lang),
        "city": _loc(branch.city_en, branch.city_ar, lang),
        **({"country": country} if country else {}),
        "address": _loc(branch.address_en, branch.address_ar, lang),
        "phone": branch.phone,
    }


class HospitalActionController(BaseController):
    """
    Executes verified hospital directory lookups and appointment booking flows
    strictly grounded in relational database records.
    """

    def __init__(self, hospital_model: HospitalModel):
        super().__init__()
        self.hospital_model = hospital_model

    async def load_directory_snapshot(self) -> DirectorySnapshot:
        hospital = await self.hospital_model.get_primary_hospital()
        branches = await self.hospital_model.list_branches()
        specializations = await self.hospital_model.list_specializations()
        doctors = await self.hospital_model.list_doctors(active_only=True)
        return DirectorySnapshot(
            hospital=hospital,
            branches=branches,
            specializations=specializations,
            doctors=doctors,
        )

    def _hospital_label(self, hospital, lang: str) -> str:
        if hospital is None:
            return self.app_settings.APP_NAME
        return _loc(hospital.name_en, hospital.name_ar, lang)

    async def list_branches(
        self,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        lang: str,
        branch_query: Optional[str] = None,
        wants_nearest: bool = False,
        user_location_query: Optional[str] = None,
        user_lat: Optional[float] = None,
        user_lon: Optional[float] = None,
        user_country: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)
        new_slots = dict(slots)

        if wants_nearest:
            ranked = DirectoryMatcher.rank_branches_by_proximity(
                user_lat=user_lat,
                user_lon=user_lon,
                branches=snapshot.branches,
                country_hint=user_country or slots.get("active_country"),
            )
            # Scope nearest results to the closest branch's country so users never get branches 1,500+ km away in another country
            primary_country = (
                getattr(ranked[0][0], "country_en", None) if ranked else None
            )
            if primary_country:
                same_country_ranked = [
                    (b, d)
                    for b, d in ranked
                    if getattr(b, "country_en", None) == primary_country
                ]
                if same_country_ranked:
                    ranked = same_country_ranked

            serialized = []
            for b, dist_km in ranked:
                item = _serialize_branch(b, lang)
                if dist_km is not None:
                    item["distance_km"] = dist_km
                serialized.append(item)

            loc_label = (user_location_query or branch_query or "").strip() or None
            nearest_item = serialized[0] if serialized else None
            no_branch_in_country = bool(
                user_country
                and not DirectoryMatcher.find_matching_branches(user_country, snapshot.branches)
            )
            recommendation_msg: Optional[str] = None
            if ranked and nearest_item:
                top_branch = ranked[0][0]
                new_slots["nearest_branch_code"] = top_branch.code
                new_slots["last_viewed_branch"] = top_branch.code
                if not no_branch_in_country and getattr(top_branch, "country_en", None):
                    new_slots["active_country"] = top_branch.country_en
                b_name = nearest_item["name"]
                b_country = nearest_item.get("country") or ""
                b_addr = nearest_item.get("address") or ""
                dist_val = nearest_item.get("distance_km")
                if lang == "ar":
                    loc_part = f" ({loc_label})" if loc_label else ""
                    dist_part = f" على بُعد حوالي {dist_val} كم" if dist_val is not None else ""
                    addr_part = f" — العنوان: {b_addr}" if b_addr else ""
                    country_part = f" ({b_country})" if b_country else ""
                    if no_branch_in_country:
                        place_txt = loc_label or user_country or ""
                        recommendation_msg = (
                            f"لا يوجد لدينا فرع حالياً في {place_txt}. "
                            f"أقرب فرع دولي متاح لنا هو فرع {b_name}{country_part}{dist_part}{addr_part}."
                        )
                    else:
                        recommendation_msg = (
                            f"أقرب فرع لك بناءً على موقعك{loc_part} هو فرع {b_name}{dist_part}{addr_part}. "
                            "يمكنك استعراض التخصصات المتاحة به أو حجز موعدك مباشرة من البطاقة أدناه."
                        )
                else:
                    loc_part = f" ({loc_label})" if loc_label else ""
                    dist_part = f" (~{dist_val} km away)" if dist_val is not None else ""
                    addr_part = f" — Address: {b_addr}" if b_addr else ""
                    country_part = f" ({b_country})" if b_country else ""
                    if no_branch_in_country:
                        place_txt = loc_label or user_country or ""
                        recommendation_msg = (
                            f"We do not currently have a branch in {place_txt}. "
                            f"Our closest international branch is the {b_name} branch{country_part}{dist_part}{addr_part}."
                        )
                    else:
                        recommendation_msg = (
                            f"Based on your location{loc_part}, your closest branch is the {b_name} branch{dist_part}{addr_part}. "
                            "You can view its available specialties or book directly below."
                        )
            elif user_country:
                c_matches = DirectoryMatcher.find_matching_branches(user_country, snapshot.branches)
                if c_matches and getattr(c_matches[0], "country_en", None):
                    new_slots["active_country"] = c_matches[0].country_en

            return (
                {
                    "action": "list_branches",
                    "status": "nearest_branches_found",
                    "hospital": hospital_name,
                    **({"hospital_id": hospital.id} if hospital else {}),
                    "requested_location": loc_label,
                    **(
                        {"no_branch_in_country": True, "requested_country": user_country}
                        if no_branch_in_country
                        else {}
                    ),
                    **({"recommendation": recommendation_msg} if recommendation_msg else {}),
                    **({"nearest_branch": nearest_item} if nearest_item else {}),
                    "branches": serialized,
                },
                new_slots,
            )

        matched_branches, err = self._resolve_branches_or_error(
            "list_branches", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots

        if len(matched_branches) == 1:
            single = matched_branches[0]
            new_slots["last_viewed_branch"] = single.code
            if getattr(single, "country_en", None):
                new_slots["active_country"] = single.country_en
            selected_branches = [single]
            branch_label = _loc(single.name_en, single.name_ar, lang)
            branch_id_val: Optional[int] = single.id
        elif len(matched_branches) > 1:
            selected_branches = matched_branches
            first = matched_branches[0]
            if getattr(first, "country_en", None):
                new_slots["active_country"] = first.country_en
            branch_label = (
                _loc(first.country_en, first.country_ar, lang)
                if getattr(first, "country_en", None) or getattr(first, "country_ar", None)
                else branch_query
            )
            branch_id_val = None
        else:
            new_slots.pop("active_country", None)
            selected_branches = snapshot.branches
            branch_label = None
            branch_id_val = None

        payload = {
            "action": "list_branches",
            "hospital": hospital_name,
            **({"hospital_id": hospital.id} if hospital else {}),
            **({"branch": branch_label} if branch_label else {}),
            **({"branch_id": branch_id_val} if branch_id_val is not None else {}),
            "branches": [_serialize_branch(b, lang) for b in selected_branches],
        }
        return payload, new_slots

    async def list_bookings(
        self,
        session_id: str,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        lang: str,
        tenant_id: str = "default",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)
        # Scope strictly to this tenant's workspace so users see all their own bookings across chats with zero cross-tenant leakage
        records = await self.hospital_model.list_bookings(tenant_id=tenant_id, limit=50)

        bookings_list: List[Dict[str, Any]] = []
        for rec in records:
            b_name = _loc(rec.branch.name_en, rec.branch.name_ar, lang) if rec.branch else ""
            s_name = (
                _loc(rec.specialization.name_en, rec.specialization.name_ar, lang)
                if rec.specialization
                else ""
            )
            d_name = _loc(rec.doctor.name_en, rec.doctor.name_ar, lang) if rec.doctor else ""
            h_name = (
                _loc(rec.hospital.name_en, rec.hospital.name_ar, lang)
                if rec.hospital
                else hospital_name
            )
            bookings_list.append(
                {
                    "booking_reference": rec.booking_reference,
                    "status": rec.status,
                    "doctor_name": d_name,
                    "doctor_id": rec.doctor_id,
                    "specialty": s_name,
                    "specialty_id": rec.specialization_id,
                    "branch": b_name,
                    "branch_id": rec.branch_id,
                    "branch_address": _loc(rec.branch.address_en, rec.branch.address_ar, lang) if rec.branch else "",
                    "branch_phone": rec.branch.phone if rec.branch else "",
                    "hospital": _format_hospital_branch(h_name, b_name, lang) if b_name else h_name,
                    "hospital_id": rec.hospital_id,
                    "available_days": list(rec.doctor.available_days or []) if rec.doctor else [],
                    **({"patient_name": rec.patient_name} if rec.patient_name else {}),
                    **({"patient_phone": rec.patient_phone} if rec.patient_phone else {}),
                    **({"patient_age": rec.patient_age} if rec.patient_age is not None else {}),
                    **({"patient_location": rec.patient_location} if rec.patient_location else {}),
                    **({"visit_type": rec.visit_type} if rec.visit_type else {}),
                    **({"preferred_day": rec.preferred_day} if rec.preferred_day else {}),
                    **({"preferred_date": rec.preferred_date} if rec.preferred_date else {}),
                    "can_modify": (
                        rec.status != "cancelled"
                        and HospitalModel.can_modify_booking(rec.preferred_date, min_days=2)
                    ),
                    "created_at": rec.created_at.isoformat() if rec.created_at else None,
                }
            )

        active_count = sum(1 for b in bookings_list if b.get("status") != "cancelled")
        cancelled_count = len(bookings_list) - active_count
        payload: Dict[str, Any] = {
            "action": "list_bookings",
            "session_id": session_id,
            "hospital": hospital_name,
            "bookings_count": len(bookings_list),
            "active_bookings_count": active_count,
            "cancelled_bookings_count": cancelled_count,
            "bookings": bookings_list,
        }
        return payload, new_slots

    @staticmethod
    def _resolve_branches_or_error(
        action: str,
        branch_query: Optional[str],
        snapshot: DirectorySnapshot,
        hospital_name: str,
        lang: str,
    ) -> Tuple[List[Branch], Optional[Dict[str, Any]]]:
        if not branch_query:
            return [], None
        matches = DirectoryMatcher.find_matching_branches(branch_query, snapshot.branches)
        if matches:
            return matches, None
        return [], {
            "action": action,
            "status": "branch_not_found",
            "requested_branch": branch_query,
            "hospital": hospital_name,
            "available_branches": [_loc(b.name_en, b.name_ar, lang) for b in snapshot.branches],
        }

    @staticmethod
    def _resolve_branch_or_error(
        action: str,
        branch_query: Optional[str],
        snapshot: DirectorySnapshot,
        hospital_name: str,
        lang: str,
    ) -> Tuple[Optional[Branch], Optional[Dict[str, Any]]]:
        if not branch_query:
            return None, None
        branch = DirectoryMatcher.match_branch(branch_query, snapshot.branches)
        if branch is not None:
            return branch, None
        return None, {
            "action": action,
            "status": "branch_not_found",
            "requested_branch": branch_query,
            "hospital": hospital_name,
            "available_branches": [_loc(b.name_en, b.name_ar, lang) for b in snapshot.branches],
        }

    @staticmethod
    def _resolve_spec_or_error(
        action: str,
        specialty_query: Optional[str],
        snapshot: DirectorySnapshot,
        hospital_name: str,
        lang: str,
    ) -> Tuple[Optional[Specialization], Optional[Dict[str, Any]]]:
        if not specialty_query:
            return None, None
        spec = DirectoryMatcher.match_specialization(specialty_query, snapshot.specializations)
        if spec is not None:
            return spec, None
        return None, {
            "action": action,
            "status": "specialty_not_found",
            "requested_specialty": specialty_query,
            "hospital": hospital_name,
            "available_specializations": [
                _loc(s.name_en, s.name_ar, lang) for s in snapshot.specializations
            ],
        }

    async def _enrich_spec_not_found_with_branch(
        self,
        err: Dict[str, Any],
        branch: Optional[Branch],
        lang: str,
    ) -> Dict[str, Any]:
        """Include the resolved branch's actual specializations when an unknown specialty is queried with a branch."""
        if branch is None:
            return err
        branch_specs = await self.hospital_model.list_specializations(branch_id=branch.id)
        return {
            **err,
            "requested_branch": _loc(branch.name_en, branch.name_ar, lang),
            "branch_id": branch.id,
            "branch_specializations": [_loc(s.name_en, s.name_ar, lang) for s in branch_specs],
        }

    async def list_specializations(
        self,
        snapshot: DirectorySnapshot,
        branch_query: Optional[str],
        slots: Dict[str, Any],
        lang: str,
        specialty_query: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)

        matched_branches, err = self._resolve_branches_or_error(
            "list_specializations", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots
        branch = matched_branches[0] if len(matched_branches) == 1 else None
        if branch is not None:
            new_slots["last_viewed_branch"] = branch.code

        spec, err = self._resolve_spec_or_error(
            "list_specializations", specialty_query, snapshot, hospital_name, lang
        )
        if err is not None:
            enriched_err = await self._enrich_spec_not_found_with_branch(err, branch, lang)
            return enriched_err, new_slots
        if spec is not None:
            new_slots["last_viewed_specialty"] = spec.code

        if len(matched_branches) > 1:
            seen_ids: set[int] = set()
            specs: List[Specialization] = []
            for mb in matched_branches:
                for sp in await self.hospital_model.list_specializations(branch_id=mb.id):
                    if sp.id not in seen_ids:
                        seen_ids.add(sp.id)
                        specs.append(sp)
            first = matched_branches[0]
            branch_label = (
                _loc(first.country_en, first.country_ar, lang)
                if getattr(first, "country_en", None) or getattr(first, "country_ar", None)
                else (branch_query or "")
            )
        else:
            specs = await self.hospital_model.list_specializations(
                branch_id=branch.id if branch else None
            )
            branch_label = (
                _loc(branch.name_en, branch.name_ar, lang)
                if branch
                else ("All Branches" if lang == "en" else "جميع الفروع")
            )
        payload: Dict[str, Any] = {
            "action": "list_specializations",
            "branch": branch_label,
            **({"branch_id": branch.id} if branch else {}),
            "hospital": hospital_name,
            "specializations": [_loc(s.name_en, s.name_ar, lang) for s in specs],
        }
        if branch is not None and spec is not None and all(s.id != spec.id for s in specs):
            alt_doctors = await self.hospital_model.list_doctors(
                specialization_id=spec.id, active_only=True
            )
            payload["status"] = "specialty_unavailable_at_branch"
            payload["requested_specialty"] = _loc(spec.name_en, spec.name_ar, lang)
            payload["available_in_branches"] = list(
                dict.fromkeys(
                    _loc(d.branch.name_en, d.branch.name_ar, lang)
                    for d in alt_doctors
                    if d.branch
                )
            )
        return payload, new_slots

    async def list_doctors(
        self,
        snapshot: DirectorySnapshot,
        branch_query: Optional[str],
        specialty_query: Optional[str],
        slots: Dict[str, Any],
        lang: str,
        doctor_query: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)

        matched_branches, err = self._resolve_branches_or_error(
            "list_doctors", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots
        branch = matched_branches[0] if len(matched_branches) == 1 else None
        if branch is not None:
            new_slots["last_viewed_branch"] = branch.code

        spec, err = self._resolve_spec_or_error(
            "list_doctors", specialty_query, snapshot, hospital_name, lang
        )
        if err is not None:
            enriched_err = await self._enrich_spec_not_found_with_branch(err, branch, lang)
            return enriched_err, new_slots
        if spec is not None:
            new_slots["last_viewed_specialty"] = spec.code

        doctors = await self.hospital_model.list_doctors(
            branch_id=branch.id if branch else None,
            specialization_id=spec.id if spec else None,
            active_only=True,
        )
        if len(matched_branches) > 1:
            allowed_branch_ids = {b.id for b in matched_branches}
            doctors = [d for d in doctors if d.branch_id in allowed_branch_ids]

        country_label = (
            _loc(matched_branches[0].country_en, matched_branches[0].country_ar, lang)
            if len(matched_branches) > 1
            and (
                getattr(matched_branches[0], "country_en", None)
                or getattr(matched_branches[0], "country_ar", None)
            )
            else None
        )

        if doctor_query and doctor_query.strip():
            matched_in_scope = DirectoryMatcher.find_matching_doctors(doctor_query, doctors)
            if matched_in_scope:
                doctors = matched_in_scope
            else:
                matched_anywhere = DirectoryMatcher.find_matching_doctors(
                    doctor_query, snapshot.doctors
                )
                if matched_anywhere:
                    primary = matched_anywhere[0]
                    return {
                        "action": "list_doctors",
                        "status": "verification_mismatch",
                        "requested_doctor": _loc(primary.name_en, primary.name_ar, lang),
                        "doctor_actual_branch": (
                            _loc(primary.branch.name_en, primary.branch.name_ar, lang)
                            if primary.branch
                            else ""
                        ),
                        "doctor_actual_specialty": (
                            _loc(
                                primary.specialization.name_en,
                                primary.specialization.name_ar,
                                lang,
                            )
                            if primary.specialization
                            else ""
                        ),
                        **({"branch": _loc(branch.name_en, branch.name_ar, lang), "branch_id": branch.id} if branch else {}),
                        **({"specialty": _loc(spec.name_en, spec.name_ar, lang), "specialty_id": spec.id} if spec else {}),
                        "hospital": hospital_name,
                        "doctors": [_serialize_doctor(d, lang) for d in matched_anywhere],
                        "alternative_doctors": [_serialize_doctor(d, lang) for d in matched_anywhere],
                    }, new_slots
                return {
                    "action": "list_doctors",
                    "status": "doctor_not_found",
                    "requested_doctor": doctor_query.strip(),
                    **({"branch": _loc(branch.name_en, branch.name_ar, lang), "branch_id": branch.id} if branch else {}),
                    **({"specialty": _loc(spec.name_en, spec.name_ar, lang), "specialty_id": spec.id} if spec else {}),
                    "hospital": hospital_name,
                    "doctors": [],
                    **({"alternative_doctors": [_serialize_doctor(d, lang) for d in doctors[:6]]} if (branch or spec) and doctors else {}),
                }, new_slots

        payload: Dict[str, Any] = {
            "action": "list_doctors",
            **({"specialty": _loc(spec.name_en, spec.name_ar, lang), "specialty_id": spec.id} if spec else {}),
            **(
                {"branch": _loc(branch.name_en, branch.name_ar, lang), "branch_id": branch.id}
                if branch
                else ({"branch": country_label} if country_label else {})
            ),
            "doctors": [_serialize_doctor(d, lang) for d in doctors],
        }
        if not doctors and (branch is not None or len(matched_branches) > 1) and spec is not None:
            ref_branch = branch or matched_branches[0]
            alt_doctors = await self.hospital_model.list_doctors(
                specialization_id=spec.id, active_only=True
            )
            alt_branches = list({d.branch.id: d.branch for d in alt_doctors if d.branch}.values())
            ranked_alt = DirectoryMatcher.rank_branches_by_proximity(
                getattr(ref_branch, "latitude", None),
                getattr(ref_branch, "longitude", None),
                alt_branches,
                country_hint=getattr(ref_branch, "country_en", None),
            )
            rank_order = {b.id: idx for idx, (b, _) in enumerate(ranked_alt)}
            alt_doctors = sorted(
                alt_doctors,
                key=lambda d: rank_order.get(
                    getattr(d, "branch_id", None) or (d.branch.id if d.branch else -1), 999
                ),
            )
            same_country_has_spec = bool(
                getattr(ref_branch, "country_en", None)
                and any(
                    d.branch and getattr(d.branch, "country_en", None) == ref_branch.country_en
                    for d in alt_doctors
                )
            )
            payload["status"] = "specialty_unavailable_at_branch"
            payload["requested_branch"] = (
                _loc(branch.name_en, branch.name_ar, lang)
                if branch is not None
                else (country_label or "")
            )
            payload["requested_specialty"] = _loc(spec.name_en, spec.name_ar, lang)
            if getattr(ref_branch, "country_en", None) and not same_country_has_spec:
                payload["unavailable_in_country"] = True
                payload["requested_country"] = _loc(ref_branch.country_en, ref_branch.country_ar, lang)
            payload["available_in_branches"] = [_loc(b.name_en, b.name_ar, lang) for b, _ in ranked_alt]
            payload["alternative_doctors"] = [_serialize_doctor(d, lang) for d in alt_doctors]
            if branch is not None:
                branch_specs = await self.hospital_model.list_specializations(branch_id=branch.id)
                payload["branch_specializations"] = [
                    _loc(s.name_en, s.name_ar, lang) for s in branch_specs
                ]
        if doctors:
            new_slots["last_viewed_doctor_codes"] = [d.code for d in doctors[:5]]
            if len(doctors) == 1:
                new_slots["last_viewed_doctor_code"] = doctors[0].code
            else:
                new_slots.pop("last_viewed_doctor_code", None)
        return payload, new_slots

    async def book_appointment(
        self,
        session_id: str,
        snapshot: DirectorySnapshot,
        doctor_query: Optional[str],
        specialty_query: Optional[str],
        branch_query: Optional[str],
        patient_note: Optional[str],
        slots: Dict[str, Any],
        lang: str,
        patient_name: Optional[str] = None,
        patient_phone: Optional[str] = None,
        patient_age: Optional[int] = None,
        patient_location: Optional[str] = None,
        visit_type: Optional[str] = None,
        preferred_day: Optional[str] = None,
        preferred_date: Optional[str] = None,
        tenant_id: str = "default",
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        if patient_name and patient_name.strip():
            new_slots["patient_name"] = patient_name.strip()
        if patient_phone and patient_phone.strip():
            new_slots["patient_phone"] = patient_phone.strip()
        if patient_age is not None:
            new_slots["patient_age"] = int(patient_age)
        if patient_location and patient_location.strip():
            new_slots["patient_location"] = patient_location.strip()
        if visit_type and visit_type.strip():
            new_slots["visit_type"] = visit_type.strip()
        if preferred_day and preferred_day.strip():
            raw_day = preferred_day.strip()
            try:
                # Guard direct callers from ever storing an ISO YYYY-MM-DD date inside preferred_day
                raw_day = date.fromisoformat(raw_day).strftime("%A")
            except ValueError:
                pass
            new_slots["preferred_day"] = raw_day
        if preferred_date and preferred_date.strip():
            clean_date = preferred_date.strip()
            new_slots["preferred_date"] = clean_date
            if not new_slots.get("preferred_day"):
                try:
                    new_slots["preferred_day"] = date.fromisoformat(clean_date).strftime("%A")
                except ValueError:
                    pass

        resolved_patient_name = new_slots.get("patient_name")
        resolved_patient_phone = new_slots.get("patient_phone")
        resolved_patient_age = new_slots.get("patient_age")
        resolved_patient_location = new_slots.get("patient_location")
        resolved_visit_type = new_slots.get("visit_type")
        resolved_preferred_day = new_slots.get("preferred_day")
        resolved_preferred_date = new_slots.get("preferred_date")

        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)

        # 1) Validate explicitly provided branch (single or country region) & specialty against real DB entities
        matched_explicit_branches, err = self._resolve_branches_or_error(
            "book_appointment", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            new_slots["booking_state"] = "collecting"
            return err, new_slots

        explicit_spec, err = self._resolve_spec_or_error(
            "book_appointment", specialty_query, snapshot, hospital_name, lang
        )
        if err is not None:
            new_slots["booking_state"] = "collecting"
            return err, new_slots
        if explicit_spec is not None:
            new_slots["specialty_code"] = explicit_spec.code

        if len(matched_explicit_branches) > 1 and not doctor_query:
            new_slots["booking_state"] = "collecting"
            resolved_spec_obj = explicit_spec or DirectoryMatcher.filter_by_code(
                snapshot.specializations,
                new_slots.get("specialty_code") or new_slots.get("suggested_specialty_code"),
            )
            filtered_country_branches = matched_explicit_branches
            if resolved_spec_obj is not None:
                with_spec = []
                for mb in matched_explicit_branches:
                    mb_specs = await self.hospital_model.list_specializations(branch_id=mb.id)
                    if any(s.id == resolved_spec_obj.id for s in mb_specs):
                        with_spec.append(mb)
                if with_spec:
                    filtered_country_branches = with_spec
            return (
                {
                    "action": "book_appointment",
                    "status": "needs_clarification",
                    "missing_fields": ["branch"],
                    **(
                        {"resolved_slots": {"specialty": _loc(resolved_spec_obj.name_en, resolved_spec_obj.name_ar, lang)}}
                        if resolved_spec_obj
                        else {}
                    ),
                    "candidates": {
                        "branches": [_serialize_branch(b, lang) for b in filtered_country_branches],
                        "specializations": [],
                        "doctors": [],
                    },
                },
                new_slots,
            )

        explicit_branch = matched_explicit_branches[0] if len(matched_explicit_branches) == 1 else None
        if explicit_branch is not None:
            new_slots["branch_code"] = explicit_branch.code

        # Merge with context slots & soft hints only when no specific doctor is chosen in this turn
        # (naming a doctor directly overrides previously viewed/collected branch or specialty unless explicitly repeated)
        branch = explicit_branch or (
            None
            if doctor_query
            else DirectoryMatcher.filter_by_code(
                snapshot.branches,
                new_slots.get("branch_code") or new_slots.get("last_viewed_branch"),
            )
        )
        spec = explicit_spec or (
            None
            if doctor_query
            else DirectoryMatcher.filter_by_code(
                snapshot.specializations,
                new_slots.get("specialty_code")
                or new_slots.get("suggested_specialty_code")
                or new_slots.get("last_viewed_specialty"),
            )
        )
        effective_doctor_query = doctor_query or new_slots.get("doctor_code")

        # 2) Resolve doctor if named/stored
        cand_limit = self.app_settings.BOOKING_CANDIDATES_LIMIT
        selected_doctor: Optional[Doctor] = None
        if effective_doctor_query:
            all_doc_matches = DirectoryMatcher.find_matching_doctors(
                effective_doctor_query, snapshot.doctors
            )
            if not all_doc_matches:
                new_slots["booking_state"] = "collecting"
                candidates = await self.hospital_model.list_doctors(
                    branch_id=branch.id if branch else None,
                    specialization_id=spec.id if spec else None,
                )
                return (
                    {
                        "action": "book_appointment",
                        "status": "doctor_not_found",
                        "requested_doctor": effective_doctor_query,
                        "hospital": hospital_name,
                        "candidates": {
                        "doctors": [_serialize_doctor(d, lang) for d in candidates[:cand_limit]]
                    },
                    },
                    new_slots,
                )

            filtered_matches = [
                d
                for d in all_doc_matches
                if (branch is None or d.branch_id == branch.id)
                and (spec is None or d.specialization_id == spec.id)
            ]

            if len(filtered_matches) == 1:
                selected_doctor = filtered_matches[0]
            elif len(filtered_matches) > 1:
                new_slots["booking_state"] = "collecting"
                return (
                    {
                        "action": "book_appointment",
                        "status": "needs_clarification",
                        "missing_fields": ["doctor_name"],
                        "candidates": {"doctors": [_serialize_doctor(d, lang) for d in filtered_matches]},
                    },
                    new_slots,
                )
            else:
                # Doctor exists in DB: conflict ONLY when current explicit request contradicts doctor's real branch/specialty
                actual_doc = all_doc_matches[0]
                has_explicit_branch_conflict = (
                    explicit_branch is not None and actual_doc.branch_id != explicit_branch.id
                )
                has_explicit_spec_conflict = (
                    explicit_spec is not None and actual_doc.specialization_id != explicit_spec.id
                )
                if has_explicit_branch_conflict or has_explicit_spec_conflict:
                    target_branch = explicit_branch if has_explicit_branch_conflict else branch
                    target_spec = (
                        explicit_spec
                        if has_explicit_spec_conflict
                        else (spec or actual_doc.specialization)
                    )
                    alternatives = await self.hospital_model.list_doctors(
                        branch_id=target_branch.id if target_branch else None,
                        specialization_id=target_spec.id if target_spec else None,
                    )
                    if not alternatives and target_branch is not None:
                        alternatives = await self.hospital_model.list_doctors(
                            branch_id=target_branch.id
                        )
                    new_slots["booking_state"] = "collecting"
                    return (
                        {
                            "action": "book_appointment",
                            "status": "verification_mismatch",
                            "requested_doctor": _loc(actual_doc.name_en, actual_doc.name_ar, lang),
                            "doctor_actual_branch": (
                                _loc(actual_doc.branch.name_en, actual_doc.branch.name_ar, lang)
                                if actual_doc.branch
                                else ""
                            ),
                            "doctor_actual_specialty": (
                                _loc(
                                    actual_doc.specialization.name_en,
                                    actual_doc.specialization.name_ar,
                                    lang,
                                )
                                if actual_doc.specialization
                                else ""
                            ),
                            "candidates": {
                                "branches": [],
                                "doctors": [_serialize_doctor(d, lang) for d in alternatives[:cand_limit]],
                            },
                        },
                        new_slots,
                    )
                # Context slot came from an earlier turn; trust the explicitly named doctor's real branch/spec
                if len(all_doc_matches) == 1:
                    selected_doctor = actual_doc

        # 3) Progressive Disclosure: Multi-suggested Specialty -> Branch -> Specialty -> Doctor (zero dead-ends)
        if selected_doctor is None:
            suggested_codes = [
                c for c in (new_slots.get("suggested_specialty_codes") or []) if isinstance(c, str)
            ]
            suggested_specs = [
                s
                for code in suggested_codes
                if (s := DirectoryMatcher.filter_by_code(snapshot.specializations, code)) is not None
            ]

            missing_fields: List[str] = []
            if branch is None:
                missing_fields.append("branch")
            if spec is None:
                missing_fields.append("specialty")
            missing_fields.append("doctor_name")

            branch_candidates: List[Dict[str, Any]] = []
            spec_candidates: List[str] = []
            doctor_candidates: List[Dict[str, Any]] = []

            if branch is not None and spec is not None:
                candidates = await self.hospital_model.list_doctors(
                    branch_id=branch.id,
                    specialization_id=spec.id,
                )
                if not candidates:
                    # Never leave the patient at a 0-doctor dead-end: rank nearest branches offering this specialty
                    alt_doctors = await self.hospital_model.list_doctors(
                        specialization_id=spec.id, active_only=True
                    )
                    branch_specs = await self.hospital_model.list_specializations(branch_id=branch.id)
                    alt_branches = list(
                        {d.branch.id: d.branch for d in alt_doctors if d.branch}.values()
                    )
                    ranked_alt = DirectoryMatcher.rank_branches_by_proximity(
                        getattr(branch, "latitude", None),
                        getattr(branch, "longitude", None),
                        alt_branches,
                        country_hint=getattr(branch, "country_en", None),
                    )
                    rank_order = {b.id: idx for idx, (b, _) in enumerate(ranked_alt)}
                    alt_doctors = sorted(
                        alt_doctors,
                        key=lambda d: rank_order.get(
                            getattr(d, "branch_id", None) or (d.branch.id if d.branch else -1),
                            999,
                        ),
                    )
                    same_country_has_spec = bool(
                        getattr(branch, "country_en", None)
                        and any(
                            d.branch and getattr(d.branch, "country_en", None) == branch.country_en
                            for d in alt_doctors
                        )
                    )
                    new_slots["booking_state"] = "collecting"
                    new_slots.pop("specialty_code", None)
                    new_slots.pop("suggested_specialty_code", None)
                    return (
                        {
                            "action": "book_appointment",
                            "status": "specialty_unavailable_at_branch",
                            "requested_branch": _loc(branch.name_en, branch.name_ar, lang),
                            "requested_specialty": _loc(spec.name_en, spec.name_ar, lang),
                            **(
                                {
                                    "unavailable_in_country": True,
                                    "requested_country": _loc(
                                        branch.country_en, branch.country_ar, lang
                                    ),
                                }
                                if getattr(branch, "country_en", None) and not same_country_has_spec
                                else {}
                            ),
                            "available_in_branches": [
                                _loc(b.name_en, b.name_ar, lang) for b, _ in ranked_alt
                            ],
                            "branch_specializations": [
                                _loc(s.name_en, s.name_ar, lang) for s in branch_specs
                            ],
                            "alternative_doctors": [_serialize_doctor(d, lang) for d in alt_doctors[:cand_limit]],
                        },
                        new_slots,
                    )
                doctor_candidates = [_serialize_doctor(d, lang) for d in candidates[:cand_limit]]
            elif branch is None and spec is None and len(suggested_specs) >= 2:
                # Multiple specialties were recommended in medical guidance -> confirm specialty choice first
                spec_candidates = [_loc(s.name_en, s.name_ar, lang) for s in suggested_specs]
            elif branch is None:
                # Filter branches to ONLY those that actually offer the resolved specialty
                if spec is not None:
                    valid_branch_ids = {
                        d.branch_id for d in snapshot.doctors if d.specialization_id == spec.id
                    }
                    eligible_branches = [b for b in snapshot.branches if b.id in valid_branch_ids]
                else:
                    eligible_branches = list(snapshot.branches)
                branch_candidates = [_serialize_branch(b, lang) for b in eligible_branches]
            elif branch is not None and spec is None:
                branch_specs = await self.hospital_model.list_specializations(branch_id=branch.id)
                suggested_set = {s.code for s in suggested_specs}
                ordered_specs = [s for s in branch_specs if s.code in suggested_set] + [
                    s for s in branch_specs if s.code not in suggested_set
                ]
                spec_candidates = [_loc(s.name_en, s.name_ar, lang) for s in ordered_specs]

            new_slots["booking_state"] = "collecting"
            return (
                {
                    "action": "book_appointment",
                    "status": "needs_clarification",
                    "missing_fields": missing_fields,
                    "resolved_slots": {
                        "branch": _loc(branch.name_en, branch.name_ar, lang) if branch else None,
                        "specialty": _loc(spec.name_en, spec.name_ar, lang) if spec else None,
                    },
                    "candidates": {
                        "branches": branch_candidates,
                        "specializations": spec_candidates,
                        "doctors": doctor_candidates,
                    },
                },
                new_slots,
            )

        # 3B) Deterministic Booking Validation Gate (Identity + Mobile + Visit Type + Schedule)
        missing_gate_fields: List[str] = []
        validation_errors: List[str] = []
        require_details = bool(self.app_settings.BOOKING_REQUIRE_PATIENT_DETAILS)
        doc_days = list(selected_doctor.available_days or [])

        # Gate 1: Schedule Date & Doctor Available Days (ALWAYS enforced whenever date/day is provided)
        if resolved_preferred_date:
            try:
                parsed_pref_date = date.fromisoformat(resolved_preferred_date)
                if parsed_pref_date < date.today():
                    validation_errors.append(
                        "التاريخ المختار أقدم من تاريخ اليوم؛ يرجى اختيار تاريخ قادم مناسب."
                        if lang == "ar"
                        else "Selected date is in the past; please choose an upcoming date."
                    )
                    resolved_preferred_date = None
                    new_slots.pop("preferred_date", None)
                    missing_gate_fields.append("preferred_date")
                else:
                    date_weekday = parsed_pref_date.strftime("%A")
                    if doc_days and date_weekday not in doc_days:
                        days_str = (
                            "، ".join(_DAY_LABELS_AR.get(d, d) for d in doc_days)
                            if lang == "ar"
                            else ", ".join(doc_days)
                        )
                        day_disp = (
                            _DAY_LABELS_AR.get(date_weekday, date_weekday)
                            if lang == "ar"
                            else date_weekday
                        )
                        validation_errors.append(
                            f"الطبيب غير متاح يوم {day_disp}؛ الأيام المتاحة هي: {days_str}."
                            if lang == "ar"
                            else f"Doctor is not available on {day_disp}; available days: {days_str}."
                        )
                        resolved_preferred_date = None
                        resolved_preferred_day = None
                        new_slots.pop("preferred_date", None)
                        new_slots.pop("preferred_day", None)
                        missing_gate_fields.append("preferred_day")
                    elif not resolved_preferred_day:
                        resolved_preferred_day = date_weekday
                        new_slots["preferred_day"] = date_weekday
            except ValueError:
                resolved_preferred_date = None
                new_slots.pop("preferred_date", None)
                missing_gate_fields.append("preferred_date")

        if resolved_preferred_day and doc_days and resolved_preferred_day not in doc_days:
            days_str = (
                "، ".join(_DAY_LABELS_AR.get(d, d) for d in doc_days)
                if lang == "ar"
                else ", ".join(doc_days)
            )
            day_disp = (
                _DAY_LABELS_AR.get(resolved_preferred_day, resolved_preferred_day)
                if lang == "ar"
                else resolved_preferred_day
            )
            validation_errors.append(
                f"الطبيب غير متاح يوم {day_disp}؛ الأيام المتاحة هي: {days_str}."
                if lang == "ar"
                else f"Doctor is not available on {day_disp}; available days: {days_str}."
            )
            resolved_preferred_day = None
            new_slots.pop("preferred_day", None)
            if "preferred_day" not in missing_gate_fields:
                missing_gate_fields.append("preferred_day")
        elif require_details and not resolved_preferred_day:
            if "preferred_day" not in missing_gate_fields:
                missing_gate_fields.append("preferred_day")

        # Gate 2: Patient Name (format always validated; required when gate is enabled)
        if resolved_patient_name:
            if not _validate_patient_name(resolved_patient_name):
                validation_errors.append(
                    "يرجى إدخال اسم المريض الثنائي الصحيح (الاسم الأول واسم العائلة، بدون أرقام)."
                    if lang == "ar"
                    else "Please provide the patient's two-part full name (first and last name, no digits)."
                )
                resolved_patient_name = None
                new_slots.pop("patient_name", None)
                missing_gate_fields.append("patient_name")
        elif require_details:
            missing_gate_fields.append("patient_name")

        # Gate 3: Patient Mobile Number (Egypt/Saudi strict validation; required when gate is enabled)
        if resolved_patient_phone:
            phone_ok, norm_phone = _validate_egypt_or_saudi_mobile(resolved_patient_phone)
            if phone_ok:
                resolved_patient_phone = norm_phone
                new_slots["patient_phone"] = norm_phone
            else:
                validation_errors.append(
                    "رقم الموبايل غير صحيح؛ يرجى إدخال رقم مصري (010/011/012/015 - 11 رقم أو +20) أو سعودي (05 - 10 أرقام أو +9665)."
                    if lang == "ar"
                    else "Invalid mobile number; enter a valid Egyptian (010/011/012/015 or +20) or Saudi (05... or +9665...) mobile number."
                )
                resolved_patient_phone = None
                new_slots.pop("patient_phone", None)
                missing_gate_fields.append("patient_phone")
        elif require_details:
            missing_gate_fields.append("patient_phone")

        # Gate 4: Visit Type (first_visit / follow_up / consultation — hospital intake standard)
        if resolved_visit_type and resolved_visit_type not in _VALID_VISIT_TYPES:
            resolved_visit_type = None
            new_slots.pop("visit_type", None)
        if require_details and not resolved_visit_type:
            missing_gate_fields.append("visit_type")

        # Gate 5: Age bounds & clinical specialty consistency (e.g., Pediatrics serves <= 18)
        if resolved_patient_age is not None:
            age_int = int(resolved_patient_age)
            if not (1 <= age_int <= 120):
                validation_errors.append(
                    "يرجى إدخال عمر صحيح بين 1 و120 سنة."
                    if lang == "ar"
                    else "Please enter a valid patient age between 1 and 120."
                )
                resolved_patient_age = None
                new_slots.pop("patient_age", None)
                if "patient_age" not in missing_gate_fields:
                    missing_gate_fields.append("patient_age")
            elif (
                selected_doctor.specialization
                and selected_doctor.specialization.code == "pediatrics"
                and age_int > 18
            ):
                validation_errors.append(
                    "عيادة طب الأطفال مخصصة لمن هم بعمر 18 سنة أو أقل؛ يرجى تأكيد عمر المريض الصحيح أو اختيار تخصص للبالغين مثل الباطنة العامة."
                    if lang == "ar"
                    else "Pediatrics is for patients aged 18 or under. Please confirm the patient's age or choose an adult specialty such as Internal Medicine."
                )
                resolved_patient_age = None
                new_slots.pop("patient_age", None)
                if "patient_age" not in missing_gate_fields:
                    missing_gate_fields.append("patient_age")

        if missing_gate_fields or validation_errors:
            new_slots["booking_state"] = "collecting"
            new_slots["doctor_code"] = selected_doctor.code
            new_slots["branch_code"] = selected_doctor.branch.code
            new_slots["specialty_code"] = selected_doctor.specialization.code
            prefill_location = resolved_patient_location or new_slots.get("user_location_query")
            verified_branch_obj = selected_doctor.branch
            verified_hospital_obj = (
                verified_branch_obj.hospital if verified_branch_obj else None
            ) or hospital
            hosp_label = self._hospital_label(verified_hospital_obj, lang)
            b_label = _loc(verified_branch_obj.name_en, verified_branch_obj.name_ar, lang)
            return (
                {
                    "action": "book_appointment",
                    "status": "needs_clarification",
                    "missing_fields": missing_gate_fields,
                    **({"validation_errors": validation_errors} if validation_errors else {}),
                    "resolved_slots": {
                        "doctor_name": _loc(selected_doctor.name_en, selected_doctor.name_ar, lang),
                        "doctor_id": selected_doctor.id,
                        "specialty": _loc(
                            selected_doctor.specialization.name_en,
                            selected_doctor.specialization.name_ar,
                            lang,
                        ),
                        "specialty_id": selected_doctor.specialization.id,
                        "branch": b_label,
                        "branch_id": verified_branch_obj.id,
                        "hospital": _format_hospital_branch(hosp_label, b_label, lang),
                        "hospital_id": verified_hospital_obj.id,
                        "available_days": doc_days,
                        "patient_name": resolved_patient_name,
                        "patient_phone": resolved_patient_phone,
                        "patient_age": resolved_patient_age,
                        "patient_location": prefill_location,
                        "visit_type": resolved_visit_type,
                        "preferred_day": resolved_preferred_day,
                        "preferred_date": resolved_preferred_date,
                    },
                    "candidates": {
                        "branches": [],
                        "specializations": [],
                        "doctors": [],
                    },
                },
                new_slots,
            )

        # 4) Verified against DB -> idempotent duplicate guard -> persist BookingRecord
        verified_branch = selected_doctor.branch
        verified_spec = selected_doctor.specialization
        verified_hospital = (verified_branch.hospital if verified_branch else None) or hospital

        existing_dup = await self.hospital_model.find_active_duplicate_booking(
            tenant_id=tenant_id or "default",
            doctor_id=selected_doctor.id,
            preferred_date=resolved_preferred_date,
            preferred_day=resolved_preferred_day,
            patient_name=resolved_patient_name,
        )
        duplicate_prevented = False
        if existing_dup is not None:
            booking_ref = existing_dup.booking_reference
            duplicate_prevented = True
            resolved_patient_name = existing_dup.patient_name or resolved_patient_name
            resolved_patient_phone = existing_dup.patient_phone or resolved_patient_phone
            resolved_patient_age = (
                existing_dup.patient_age
                if existing_dup.patient_age is not None
                else resolved_patient_age
            )
            resolved_patient_location = (
                existing_dup.patient_location or resolved_patient_location
            )
            resolved_visit_type = existing_dup.visit_type or resolved_visit_type
            resolved_preferred_day = existing_dup.preferred_day or resolved_preferred_day
            resolved_preferred_date = existing_dup.preferred_date or resolved_preferred_date
        else:
            ref_prefix = (
                (verified_hospital.code or self.app_settings.BOOKING_REF_PREFIX).upper()[:4]
                if verified_hospital
                else self.app_settings.BOOKING_REF_PREFIX.upper()
            )
            seq = await self.hospital_model.next_booking_sequence()
            booking_ref = f"{ref_prefix}-{date.today().strftime('%y%m%d')}-{seq:04d}"
            await self.hospital_model.create_booking_record(
                booking_reference=booking_ref,
                session_id=session_id,
                tenant_id=tenant_id or "default",
                hospital_id=verified_hospital.id,
                branch_id=verified_branch.id,
                specialization_id=verified_spec.id,
                doctor_id=selected_doctor.id,
                patient_name=resolved_patient_name,
                patient_phone=resolved_patient_phone,
                patient_age=resolved_patient_age,
                patient_location=resolved_patient_location,
                visit_type=resolved_visit_type,
                preferred_day=resolved_preferred_day,
                preferred_date=resolved_preferred_date,
                patient_note=patient_note,
            )

        # Reset booking state machine & patient-specific slots cleanly so booking for another family member never leaks age/name
        new_slots["booking_state"] = "idle"
        for transient_key in (
            "pending_action",
            "doctor_code",
            "branch_code",
            "specialty_code",
            "suggested_specialty_code",
            "suggested_specialty_codes",
            "last_viewed_branch",
            "last_viewed_specialty",
            "preferred_day",
            "preferred_date",
            "visit_type",
            "patient_name",
            "patient_age",
            "patient_location",
        ):
            new_slots.pop(transient_key, None)
        new_slots["last_booking_reference"] = booking_ref

        hosp_name = self._hospital_label(verified_hospital, lang)
        branch_name = _loc(verified_branch.name_en, verified_branch.name_ar, lang)
        spec_name = _loc(verified_spec.name_en, verified_spec.name_ar, lang)
        doc_name = _loc(selected_doctor.name_en, selected_doctor.name_ar, lang)

        payload = {
            "action": "book_appointment",
            "status": "verified",
            **({"duplicate_prevented": True} if duplicate_prevented else {}),
            "booking_reference": booking_ref,
            "doctor_name": doc_name,
            "doctor_id": selected_doctor.id,
            "specialty": spec_name,
            "specialty_id": verified_spec.id,
            "branch": branch_name,
            "branch_id": verified_branch.id,
            "hospital": _format_hospital_branch(hosp_name, branch_name, lang),
            "hospital_id": verified_hospital.id,
            **({"patient_name": resolved_patient_name} if resolved_patient_name else {}),
            **({"patient_phone": resolved_patient_phone} if resolved_patient_phone else {}),
            **({"patient_age": resolved_patient_age} if resolved_patient_age is not None else {}),
            **({"patient_location": resolved_patient_location} if resolved_patient_location else {}),
            **({"visit_type": resolved_visit_type} if resolved_visit_type else {}),
            **({"preferred_day": resolved_preferred_day} if resolved_preferred_day else {}),
            **({"preferred_date": resolved_preferred_date} if resolved_preferred_date else {}),
            **({"branch_address": _loc(verified_branch.address_en, verified_branch.address_ar, lang)} if verified_branch.address_en else {}),
            **({"branch_phone": verified_branch.phone} if verified_branch.phone else {}),
        }
        return payload, new_slots
