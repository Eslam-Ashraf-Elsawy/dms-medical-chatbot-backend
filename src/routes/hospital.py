from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, status

from helpers.entity_matcher import DirectoryMatcher

hospital_router = APIRouter(prefix="/api/v1/hospital", tags=["hospital"])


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
