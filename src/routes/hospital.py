from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from helpers.entity_matcher import DirectoryMatcher
from models.HospitalModel import HospitalModel

hospital_router = APIRouter(prefix="/api/v1/hospital", tags=["hospital"])


class BookingUpdateRequest(BaseModel):
    preferred_day: Optional[str] = Field(default=None, max_length=40)
    preferred_date: Optional[str] = Field(default=None, max_length=20)
    patient_phone: Optional[str] = Field(default=None, max_length=40)
    visit_type: Optional[str] = Field(default=None, max_length=32)


def _serialize_booking_record(r) -> dict:
    return {
        "booking_reference": r.booking_reference,
        "session_id": r.session_id,
        "status": r.status,
        "doctor_id": r.doctor_id,
        "doctor_name_en": r.doctor.name_en if r.doctor else "",
        "doctor_name_ar": r.doctor.name_ar if r.doctor else "",
        "available_days": list(r.doctor.available_days or []) if r.doctor else [],
        "specialty_id": r.specialization_id,
        "specialty_en": r.specialization.name_en if r.specialization else "",
        "specialty_ar": r.specialization.name_ar if r.specialization else "",
        "branch_id": r.branch_id,
        "branch_en": r.branch.name_en if r.branch else "",
        "branch_ar": r.branch.name_ar if r.branch else "",
        "branch_address_en": r.branch.address_en if r.branch else "",
        "branch_address_ar": r.branch.address_ar if r.branch else "",
        "branch_phone": r.branch.phone if r.branch else "",
        "hospital_en": r.hospital.name_en if r.hospital else "",
        "hospital_ar": r.hospital.name_ar if r.hospital else "",
        "patient_name": r.patient_name,
        "patient_phone": r.patient_phone,
        "patient_age": r.patient_age,
        "patient_location": r.patient_location,
        "visit_type": r.visit_type,
        "preferred_day": r.preferred_day,
        "preferred_date": r.preferred_date,
        "can_modify": (
            r.status != "cancelled" and HospitalModel.can_modify_booking(r.preferred_date, min_days=2)
        ),
        "created_at": r.created_at.isoformat() if r.created_at else None,
    }


@hospital_router.get("")
async def hospital_overview_endpoint(request: Request):
    hospital_model = request.app.state.hospital_model
    hospital = await hospital_model.get_primary_hospital()
    if hospital is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Hospital group not seeded."
        )
    branches = await hospital_model.list_branches()
    specs = await hospital_model.list_specializations()
    doctors = await hospital_model.list_doctors(active_only=True)
    return {
        "hospital": {
            "id": hospital.id,
            "code": hospital.code,
            "name_en": hospital.name_en,
            "name_ar": hospital.name_ar,
            "description_en": hospital.description_en,
            "description_ar": hospital.description_ar,
        },
        "counts": {
            "branches": len(branches),
            "specializations": len(specs),
            "doctors": len(doctors),
        },
    }


@hospital_router.get("/branches")
async def list_branches_endpoint(request: Request):
    hospital_model = request.app.state.hospital_model
    branches = await hospital_model.list_branches()
    return {
        "branches": [
            {
                "id": b.id,
                "code": b.code,
                "name_en": b.name_en,
                "name_ar": b.name_ar,
                "city_en": b.city_en,
                "city_ar": b.city_ar,
                "address_en": b.address_en,
                "address_ar": b.address_ar,
                "phone": b.phone,
            }
            for b in branches
        ]
    }


@hospital_router.get("/specializations")
async def list_specializations_endpoint(
    request: Request,
    branch_id: Optional[int] = Query(default=None),
    branch: Optional[str] = Query(default=None),
):
    hospital_model = request.app.state.hospital_model
    resolved_branch_id = branch_id
    if branch and resolved_branch_id is None:
        branches = await hospital_model.list_branches()
        matched = DirectoryMatcher.match_branch(branch, branches)
        if matched is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Branch '{branch}' not found.",
            )
        resolved_branch_id = matched.id

    specs = await hospital_model.list_specializations(branch_id=resolved_branch_id)
    return {
        "branch_id": resolved_branch_id,
        "specializations": [
            {
                "id": s.id,
                "code": s.code,
                "name_en": s.name_en,
                "name_ar": s.name_ar,
            }
            for s in specs
        ],
    }


@hospital_router.get("/doctors")
async def list_doctors_endpoint(
    request: Request,
    branch_id: Optional[int] = Query(default=None),
    branch: Optional[str] = Query(default=None),
    specialization_id: Optional[int] = Query(default=None),
    specialty: Optional[str] = Query(default=None),
):
    hospital_model = request.app.state.hospital_model

    resolved_branch_id = branch_id
    if branch and resolved_branch_id is None:
        branches = await hospital_model.list_branches()
        matched_b = DirectoryMatcher.match_branch(branch, branches)
        if matched_b is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Branch '{branch}' not found.",
            )
        resolved_branch_id = matched_b.id

    resolved_spec_id = specialization_id
    if specialty and resolved_spec_id is None:
        specs = await hospital_model.list_specializations()
        matched_s = DirectoryMatcher.match_specialization(specialty, specs)
        if matched_s is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Specialization '{specialty}' not found.",
            )
        resolved_spec_id = matched_s.id

    doctors = await hospital_model.list_doctors(
        branch_id=resolved_branch_id,
        specialization_id=resolved_spec_id,
        active_only=True,
    )
    return {
        "doctors": [
            {
                "id": d.id,
                "code": d.code,
                "name_en": d.name_en,
                "name_ar": d.name_ar,
                "title_en": d.title_en,
                "title_ar": d.title_ar,
                "available_days": d.available_days,
                "branch": {
                    "id": d.branch.id,
                    "code": d.branch.code,
                    "name_en": d.branch.name_en,
                    "name_ar": d.branch.name_ar,
                }
                if d.branch
                else None,
                "specialization": {
                    "id": d.specialization.id,
                    "code": d.specialization.code,
                    "name_en": d.specialization.name_en,
                    "name_ar": d.specialization.name_ar,
                }
                if d.specialization
                else None,
            }
            for d in doctors
        ]
    }


@hospital_router.get("/bookings")
async def list_bookings_endpoint(
    request: Request,
    session_id: Optional[str] = Query(default=None),
    tenant_id: str = Query(default="default"),
    limit: int = Query(default=50, ge=1, le=200),
):
    hospital_model = request.app.state.hospital_model
    records = await hospital_model.list_bookings(
        session_id=session_id, tenant_id=tenant_id, limit=limit
    )
    return {"bookings": [_serialize_booking_record(r) for r in records]}


@hospital_router.patch("/bookings/{booking_reference}")
async def update_booking_endpoint(
    request: Request,
    booking_reference: str,
    body: BookingUpdateRequest,
    tenant_id: str = Query(default="default"),
):
    hospital_model = request.app.state.hospital_model
    try:
        updated = await hospital_model.update_booking(
            booking_reference=booking_reference,
            preferred_day=body.preferred_day,
            preferred_date=body.preferred_date,
            patient_phone=body.patient_phone,
            visit_type=body.visit_type,
            tenant_id=tenant_id,
        )
    except ValueError as exc:
        code = str(exc)
        if code == "ALREADY_CANCELLED":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Cancelled bookings cannot be modified.",
            ) from exc
        if code == "NEW_DATE_TOO_SOON":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="New appointment date must be at least 2 days ahead.",
            ) from exc
        if code == "DOCTOR_UNAVAILABLE_DAY":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Selected day is outside the doctor's available schedule.",
            ) from exc
        if code == "INVALID_PHONE":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid Egyptian or Saudi mobile number.",
            ) from exc
        if code == "INVALID_DATE":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid appointment date format (expected YYYY-MM-DD).",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Edits and cancellations are only permitted at least 2 days (48 hours) before the appointment.",
        ) from exc

    if updated is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Booking not found.")
    return {"booking": _serialize_booking_record(updated)}


@hospital_router.post("/bookings/{booking_reference}/cancel")
async def cancel_booking_endpoint(
    request: Request,
    booking_reference: str,
    tenant_id: str = Query(default="default"),
):
    hospital_model = request.app.state.hospital_model
    try:
        cancelled = await hospital_model.cancel_booking(
            booking_reference=booking_reference, tenant_id=tenant_id
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Edits and cancellations are only permitted at least 2 days (48 hours) before the appointment.",
        ) from exc

    if cancelled is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Booking not found.")
    return {"booking": _serialize_booking_record(cancelled)}
