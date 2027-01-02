from typing import Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

workspace_router = APIRouter(prefix="/api/v1/workspace", tags=["workspace"])


class WorkspaceRegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=3, max_length=120)
    pin: str = Field(..., min_length=4, max_length=6)
    tenant_id: str = Field(..., min_length=3, max_length=64)
    email: Optional[str] = Field(default=None, max_length=150)
    phone: Optional[str] = Field(default=None, max_length=40)
    age: Optional[str] = Field(default=None, max_length=10)
    location: Optional[str] = Field(default=None, max_length=150)
    visit_type: Optional[str] = Field(default=None, max_length=32)


class WorkspaceLoginRequest(BaseModel):
    full_name: str = Field(..., min_length=3, max_length=120)
    pin: str = Field(..., min_length=4, max_length=6)


class WorkspaceProfileUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=120)
    email: Optional[str] = Field(default=None, max_length=150)
    phone: Optional[str] = Field(default=None, max_length=40)
    age: Optional[str] = Field(default=None, max_length=10)
    location: Optional[str] = Field(default=None, max_length=150)
    visit_type: Optional[str] = Field(default=None, max_length=32)


def _serialize_account(acc) -> dict:
    return {
        "tenant_id": acc.tenant_id,
        "display_name": acc.display_name,
        "email": acc.email or "",
        "phone": acc.phone or "",
        "age": acc.age or "",
        "location": acc.location or "",
        "visit_type": acc.visit_type or "first_visit",
    }


@workspace_router.post("/register")
async def register_workspace_endpoint(request: Request, body: WorkspaceRegisterRequest):
    workspace_model = request.app.state.workspace_model
    try:
        account = await workspace_model.register_account(
            full_name=body.full_name,
            pin=body.pin,
            tenant_id=body.tenant_id,
            email=body.email,
            phone=body.phone,
            age=body.age,
            location=body.location,
            visit_type=body.visit_type,
        )
    except ValueError as exc:
        code = str(exc)
        if code == "NAME_TAKEN":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This full name is already registered. Choose a different name or sign in with your PIN.",
            ) from exc
        if code == "INVALID_NAME":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please enter a two-part full name (first and last name, letters only).",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PIN must be 4 to 6 digits.",
        ) from exc

    return {"status": "registered", "account": _serialize_account(account)}


@workspace_router.post("/login")
async def login_workspace_endpoint(request: Request, body: WorkspaceLoginRequest):
    workspace_model = request.app.state.workspace_model
    account = await workspace_model.authenticate_account(
        full_name=body.full_name,
        pin=body.pin,
    )
    if account is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid full name or PIN. Please check your credentials and try again.",
        )
    return {"status": "authenticated", "account": _serialize_account(account)}


@workspace_router.get("/me")
async def get_workspace_me_endpoint(
    request: Request,
    tenant_id: str = Query(..., min_length=3, max_length=64),
):
    workspace_model = request.app.state.workspace_model
    account = await workspace_model.get_by_tenant(tenant_id)
    if account is None:
        return {"registered": False, "account": None}
    return {"registered": True, "account": _serialize_account(account)}


@workspace_router.patch("/profile")
async def update_workspace_profile_endpoint(
    request: Request,
    body: WorkspaceProfileUpdateRequest,
    tenant_id: str = Query(..., min_length=3, max_length=64),
):
    workspace_model = request.app.state.workspace_model
    try:
        account = await workspace_model.update_profile(
            tenant_id=tenant_id,
            display_name=body.display_name,
            email=body.email,
            phone=body.phone,
            age=body.age,
            location=body.location,
            visit_type=body.visit_type,
        )
    except ValueError as exc:
        code = str(exc)
        if code == "NAME_TAKEN":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This full name is already registered.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please enter a valid two-part full name.",
        ) from exc

    if account is None:
        return {"updated": False, "account": None}
    return {"updated": True, "account": _serialize_account(account)}


class WorkspaceChangePinRequest(BaseModel):
    current_pin: str = Field(..., min_length=4, max_length=6)
    new_pin: str = Field(..., min_length=4, max_length=6)


@workspace_router.post("/change-pin")
async def change_workspace_pin_endpoint(
    request: Request,
    body: WorkspaceChangePinRequest,
    tenant_id: str = Query(..., min_length=3, max_length=64),
):
    workspace_model = request.app.state.workspace_model
    try:
        account = await workspace_model.change_pin(
            tenant_id=tenant_id,
            current_pin=body.current_pin,
            new_pin=body.new_pin,
        )
    except ValueError as exc:
        if str(exc) == "WRONG_CURRENT_PIN":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Current PIN is incorrect.",
            ) from exc
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PIN must be 4 to 6 digits.",
        ) from exc

    if account is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Workspace account not found.",
        )
    return {"status": "pin_updated"}
