import hashlib
import hmac
import re
import secrets
from typing import Optional

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from models.db_schemes import WorkspaceAccount

_ARABIC_DIGITS_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_PIN_RE = re.compile(r"^\d{4,6}$")
_NAME_WORD_RE = re.compile(r"^[A-Za-z\u0621-\u064A'\-]{2,}$")


def normalize_workspace_name(raw: str) -> str:
    """Normalizes bilingual full name for case/whitespace/Arabic-variant uniqueness checks."""
    cleaned = re.sub(r"\s+", " ", (raw or "").strip()).lower()
    cleaned = (
        cleaned.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )
    return cleaned


def validate_two_part_name(raw: str) -> bool:
    """Requires at least two valid name parts (first + last name) with >= 2 letters each."""
    cleaned = re.sub(r"\s+", " ", (raw or "").strip())
    parts = [p for p in cleaned.split(" ") if p]
    if len(parts) < 2 or len(cleaned) > 120:
        return False
    return all(bool(_NAME_WORD_RE.match(part)) for part in parts)


def normalize_pin(raw: str) -> Optional[str]:
    ascii_pin = (raw or "").strip().translate(_ARABIC_DIGITS_MAP)
    if not _PIN_RE.match(ascii_pin):
        return None
    return ascii_pin


def hash_pin(pin: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return f"{salt}${dk.hex()}"


def verify_pin(pin: str, stored_hash: str) -> bool:
    if "$" not in (stored_hash or ""):
        return False
    salt, expected_hex = stored_hash.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt.encode("utf-8"), 120_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


class WorkspaceModel:
    """Manages lightweight PIN-protected reviewer workspaces with zero email friction."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]):
        self.session_factory = session_factory

    async def get_by_tenant(self, tenant_id: str) -> Optional[WorkspaceAccount]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.tenant_id == tenant_id)
            )
            return res.scalar_one_or_none()

    async def register_account(
        self,
        full_name: str,
        pin: str,
        tenant_id: str,
        email: Optional[str] = None,
        phone: Optional[str] = None,
        age: Optional[str] = None,
        location: Optional[str] = None,
        visit_type: Optional[str] = None,
    ) -> WorkspaceAccount:
        if not validate_two_part_name(full_name):
            raise ValueError("INVALID_NAME")
        clean_pin = normalize_pin(pin)
        if clean_pin is None:
            raise ValueError("INVALID_PIN")

        clean_display = re.sub(r"\s+", " ", full_name.strip())
        norm_name = normalize_workspace_name(clean_display)
        clean_tenant = re.sub(r"[^a-zA-Z0-9_-]", "", (tenant_id or "").strip())[:48]
        if len(clean_tenant) < 3:
            clean_tenant = f"usr_{secrets.token_hex(4)}"

        async with self.session_factory() as db:
            existing_name = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.normalized_name == norm_name)
            )
            if existing_name.scalar_one_or_none() is not None:
                raise ValueError("NAME_TAKEN")

            existing_tenant = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.tenant_id == clean_tenant)
            )
            current = existing_tenant.scalar_one_or_none()
            if current is not None:
                current.normalized_name = norm_name
                current.display_name = clean_display
                current.pin_hash = hash_pin(clean_pin)
                current.email = (email or "").strip() or None
                current.phone = (phone or "").strip() or None
                current.age = (age or "").strip() or None
                current.location = (location or "").strip() or None
                current.visit_type = (visit_type or "").strip() or None
                await db.commit()
                await db.refresh(current)
                return current

            account = WorkspaceAccount(
                normalized_name=norm_name,
                display_name=clean_display,
                pin_hash=hash_pin(clean_pin),
                tenant_id=clean_tenant,
                email=(email or "").strip() or None,
                phone=(phone or "").strip() or None,
                age=(age or "").strip() or None,
                location=(location or "").strip() or None,
                visit_type=(visit_type or "").strip() or None,
            )
            db.add(account)
            await db.commit()
            await db.refresh(account)
            return account

    async def authenticate_account(self, full_name: str, pin: str) -> Optional[WorkspaceAccount]:
        clean_pin = normalize_pin(pin)
        if clean_pin is None:
            return None
        norm_name = normalize_workspace_name(full_name)
        if not norm_name:
            return None
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.normalized_name == norm_name)
            )
            account = res.scalar_one_or_none()
            if account is None:
                return None
            if not verify_pin(clean_pin, account.pin_hash):
                return None
            return account

    async def update_profile(
        self,
        tenant_id: str,
        display_name: Optional[str] = None,
        email: Optional[str] = None,
        phone: Optional[str] = None,
        age: Optional[str] = None,
        location: Optional[str] = None,
        visit_type: Optional[str] = None,
    ) -> Optional[WorkspaceAccount]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.tenant_id == tenant_id)
            )
            account = res.scalar_one_or_none()
            if account is None:
                return None
            if display_name is not None and display_name.strip():
                if not validate_two_part_name(display_name):
                    raise ValueError("INVALID_NAME")
                new_norm = normalize_workspace_name(display_name)
                if new_norm != account.normalized_name:
                    clash = await db.execute(
                        sa.select(WorkspaceAccount).where(
                            WorkspaceAccount.normalized_name == new_norm
                        )
                    )
                    if clash.scalar_one_or_none() is not None:
                        raise ValueError("NAME_TAKEN")
                    account.normalized_name = new_norm
                account.display_name = re.sub(r"\s+", " ", display_name.strip())
            if email is not None:
                account.email = email.strip() or None
            if phone is not None:
                account.phone = phone.strip() or None
            if age is not None:
                account.age = age.strip() or None
            if location is not None:
                account.location = location.strip() or None
            if visit_type is not None:
                account.visit_type = visit_type.strip() or None
            await db.commit()
            await db.refresh(account)
            return account

    async def change_pin(
        self,
        tenant_id: str,
        current_pin: str,
        new_pin: str,
    ) -> Optional[WorkspaceAccount]:
        clean_current = normalize_pin(current_pin)
        clean_new = normalize_pin(new_pin)
        if clean_current is None or clean_new is None:
            raise ValueError("INVALID_PIN")
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(WorkspaceAccount).where(WorkspaceAccount.tenant_id == tenant_id)
            )
            account = res.scalar_one_or_none()
            if account is None:
                return None
            if not verify_pin(clean_current, account.pin_hash):
                raise ValueError("WRONG_CURRENT_PIN")
            account.pin_hash = hash_pin(clean_new)
            await db.commit()
            await db.refresh(account)
            return account
