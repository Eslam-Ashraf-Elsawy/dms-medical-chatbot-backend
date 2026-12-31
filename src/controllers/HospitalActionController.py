from typing import Any, Dict, List, Optional, Tuple
from uuid import uuid4

from controllers.BaseController import BaseController
from helpers.entity_matcher import DirectoryMatcher, DirectorySnapshot
from models.db_schemes import Branch, Doctor, Specialization
from models.HospitalModel import HospitalModel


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
    return {
        "branch_id": branch.id,
        "code": branch.code,
        "name": _loc(branch.name_en, branch.name_ar, lang),
        "city": _loc(branch.city_en, branch.city_ar, lang),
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
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)
        new_slots = dict(slots)

        branch, err = self._resolve_branch_or_error(
            "list_branches", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots
        if branch is not None:
            new_slots["last_viewed_branch"] = branch.code
            selected_branches = [branch]
        else:
            selected_branches = snapshot.branches

        payload = {
            "action": "list_branches",
            "hospital": hospital_name,
            **({"hospital_id": hospital.id} if hospital else {}),
            **({"branch": _loc(branch.name_en, branch.name_ar, lang), "branch_id": branch.id} if branch else {}),
            "branches": [_serialize_branch(b, lang) for b in selected_branches],
        }
        return payload, new_slots

    async def list_bookings(
        self,
        session_id: str,
        snapshot: DirectorySnapshot,
        slots: Dict[str, Any],
        lang: str,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)
        records = await self.hospital_model.list_bookings_by_session(session_id)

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
                    "hospital": _format_hospital_branch(h_name, b_name, lang) if b_name else h_name,
                    "hospital_id": rec.hospital_id,
                    "created_at": rec.created_at.isoformat() if rec.created_at else None,
                }
            )

        payload: Dict[str, Any] = {
            "action": "list_bookings",
            "session_id": session_id,
            "hospital": hospital_name,
            "bookings_count": len(bookings_list),
            "bookings": bookings_list,
        }
        return payload, new_slots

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

        branch, err = self._resolve_branch_or_error(
            "list_specializations", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots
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
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)

        branch, err = self._resolve_branch_or_error(
            "list_doctors", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            return err, new_slots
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

        payload: Dict[str, Any] = {
            "action": "list_doctors",
            **({"specialty": _loc(spec.name_en, spec.name_ar, lang), "specialty_id": spec.id} if spec else {}),
            **({"branch": _loc(branch.name_en, branch.name_ar, lang), "branch_id": branch.id} if branch else {}),
            "doctors": [_serialize_doctor(d, lang) for d in doctors],
        }
        if not doctors and branch is not None and spec is not None:
            alt_doctors = await self.hospital_model.list_doctors(
                specialization_id=spec.id, active_only=True
            )
            branch_specs = await self.hospital_model.list_specializations(branch_id=branch.id)
            payload["status"] = "specialty_unavailable_at_branch"
            payload["available_in_branches"] = list(
                dict.fromkeys(
                    _loc(d.branch.name_en, d.branch.name_ar, lang)
                    for d in alt_doctors
                    if d.branch
                )
            )
            payload["alternative_doctors"] = [_serialize_doctor(d, lang) for d in alt_doctors]
            payload["branch_specializations"] = [
                _loc(s.name_en, s.name_ar, lang) for s in branch_specs
            ]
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
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        new_slots = dict(slots)
        hospital = snapshot.hospital
        hospital_name = self._hospital_label(hospital, lang)

        # 1) Validate explicitly provided branch & specialty against real DB entities
        explicit_branch, err = self._resolve_branch_or_error(
            "book_appointment", branch_query, snapshot, hospital_name, lang
        )
        if err is not None:
            new_slots["booking_state"] = "collecting"
            return err, new_slots
        if explicit_branch is not None:
            new_slots["branch_code"] = explicit_branch.code

        explicit_spec, err = self._resolve_spec_or_error(
            "book_appointment", specialty_query, snapshot, hospital_name, lang
        )
        if err is not None:
            new_slots["booking_state"] = "collecting"
            return err, new_slots
        if explicit_spec is not None:
            new_slots["specialty_code"] = explicit_spec.code

        # Merge with context slots & soft hints only when narrowing candidates (not constraining a uniquely named doctor)
        branch = explicit_branch or DirectoryMatcher.filter_by_code(
            snapshot.branches,
            new_slots.get("branch_code")
            or (None if doctor_query else new_slots.get("last_viewed_branch")),
        )
        spec = explicit_spec or DirectoryMatcher.filter_by_code(
            snapshot.specializations,
            new_slots.get("specialty_code")
            or new_slots.get("suggested_specialty_code")
            or (None if doctor_query else new_slots.get("last_viewed_specialty")),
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
                # Doctor exists in DB, but does not match requested branch and/or specialty
                actual_doc = all_doc_matches[0]
                if explicit_branch or explicit_spec:
                    alternatives = await self.hospital_model.list_doctors(
                        branch_id=branch.id if branch else None,
                        specialization_id=spec.id if spec else None,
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
                                "doctors": [_serialize_doctor(d, lang) for d in alternatives]
                            },
                        },
                        new_slots,
                    )
                # Context slot came from an earlier unrelated turn; trust the named doctor's real branch/spec
                if len(all_doc_matches) == 1:
                    selected_doctor = actual_doc

        # 3) If doctor still not chosen, guide structured clarification with DB candidates
        if selected_doctor is None:
            candidates = await self.hospital_model.list_doctors(
                branch_id=branch.id if branch else None,
                specialization_id=spec.id if spec else None,
            )
            missing_fields: List[str] = []
            if branch is None:
                missing_fields.append("branch")
            if spec is None:
                missing_fields.append("specialty")
            missing_fields.append("doctor_name")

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
                        "branches": [_serialize_branch(b, lang) for b in snapshot.branches]
                        if branch is None
                        else [],
                        "doctors": [_serialize_doctor(d, lang) for d in candidates[:cand_limit]],
                    },
                },
                new_slots,
            )

        # 4) Verified against DB -> derive canonical branch/specialty/hospital & persist BookingRecord
        verified_branch = selected_doctor.branch
        verified_spec = selected_doctor.specialization
        verified_hospital = (verified_branch.hospital if verified_branch else None) or hospital

        ref_prefix = (
            (verified_hospital.code or self.app_settings.BOOKING_REF_PREFIX).upper()[:4]
            if verified_hospital
            else self.app_settings.BOOKING_REF_PREFIX.upper()
        )
        booking_ref = f"{ref_prefix}-{uuid4().hex[:8].upper()}"
        await self.hospital_model.create_booking_record(
            booking_reference=booking_ref,
            session_id=session_id,
            hospital_id=verified_hospital.id,
            branch_id=verified_branch.id,
            specialization_id=verified_spec.id,
            doctor_id=selected_doctor.id,
            patient_note=patient_note,
        )

        # Reset booking state machine cleanly so subsequent bookings in the same session start fresh
        new_slots["booking_state"] = "idle"
        for transient_key in (
            "pending_action",
            "doctor_code",
            "branch_code",
            "specialty_code",
            "suggested_specialty_code",
            "last_viewed_branch",
            "last_viewed_specialty",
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
            "booking_reference": booking_ref,
            "doctor_name": doc_name,
            "doctor_id": selected_doctor.id,
            "specialty": spec_name,
            "specialty_id": verified_spec.id,
            "branch": branch_name,
            "branch_id": verified_branch.id,
            "hospital": _format_hospital_branch(hosp_name, branch_name, lang),
            "hospital_id": verified_hospital.id,
        }
        return payload, new_slots
