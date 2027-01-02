import re
from datetime import date
from typing import List, Optional

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from sqlalchemy.orm import selectinload

from models.db_schemes import (
    BookingRecord,
    Branch,
    BranchSpecialization,
    Doctor,
    HospitalGroup,
    Specialization,
)

_ARABIC_DIGITS_MAP = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_EGYPT_SAUDI_MOBILE_RE = re.compile(
    r"^(?:01[0125]\d{8}|\+201[0125]\d{8}|05[013456789]\d{7}|\+9665[013456789]\d{7})$"
)


class HospitalModel:
    """Short-lived async data model for structured hospital directory queries and booking persistence."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]):
        self.session_factory = session_factory

    async def get_primary_hospital(self) -> Optional[HospitalGroup]:
        async with self.session_factory() as db:
            res = await db.execute(sa.select(HospitalGroup).limit(1))
            return res.scalar_one_or_none()

    async def list_branches(self) -> List[Branch]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(Branch).options(selectinload(Branch.hospital)).order_by(Branch.id)
            )
            return list(res.scalars().all())

    async def list_specializations(self, branch_id: Optional[int] = None) -> List[Specialization]:
        async with self.session_factory() as db:
            stmt = sa.select(Specialization).order_by(Specialization.id)
            if branch_id is not None:
                stmt = (
                    sa.select(Specialization)
                    .join(
                        BranchSpecialization,
                        BranchSpecialization.specialization_id == Specialization.id,
                    )
                    .where(BranchSpecialization.branch_id == branch_id)
                    .order_by(Specialization.id)
                )
            res = await db.execute(stmt)
            return list(res.scalars().all())

    async def list_doctors(
        self,
        branch_id: Optional[int] = None,
        specialization_id: Optional[int] = None,
        active_only: bool = True,
    ) -> List[Doctor]:
        async with self.session_factory() as db:
            stmt = (
                sa.select(Doctor)
                .options(
                    selectinload(Doctor.branch).selectinload(Branch.hospital),
                    selectinload(Doctor.specialization),
                )
                .order_by(Doctor.id)
            )
            if active_only:
                stmt = stmt.where(Doctor.is_active.is_(True))
            if branch_id is not None:
                stmt = stmt.where(Doctor.branch_id == branch_id)
            if specialization_id is not None:
                stmt = stmt.where(Doctor.specialization_id == specialization_id)
            res = await db.execute(stmt)
            return list(res.scalars().all())

    async def next_booking_sequence(self) -> int:
        async with self.session_factory() as db:
            res = await db.execute(sa.select(sa.func.max(BookingRecord.id)))
            max_id = res.scalar_one_or_none() or 0
            return int(max_id) + 1

    @staticmethod
    def can_modify_booking(preferred_date: Optional[str], min_days: int = 2) -> bool:
        """Allow edit/cancel only when at least 2 days remain before the appointment date."""
        if not preferred_date:
            return True
        try:
            target = date.fromisoformat(preferred_date.strip())
        except ValueError:
            return True
        return (target - date.today()).days >= min_days

    async def find_active_duplicate_booking(
        self,
        tenant_id: str,
        doctor_id: int,
        preferred_date: Optional[str] = None,
        preferred_day: Optional[str] = None,
        patient_name: Optional[str] = None,
    ) -> Optional[BookingRecord]:
        """Return an existing non-cancelled booking matching the same tenant, doctor, date/day, and patient."""
        async with self.session_factory() as db:
            stmt = (
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .where(
                    BookingRecord.tenant_id == (tenant_id or "default"),
                    BookingRecord.doctor_id == doctor_id,
                    BookingRecord.status != "cancelled",
                )
                .order_by(BookingRecord.id.desc())
            )
            if preferred_date:
                stmt = stmt.where(BookingRecord.preferred_date == preferred_date)
            elif preferred_day:
                stmt = stmt.where(BookingRecord.preferred_day == preferred_day)
            res = await db.execute(stmt)
            candidates = list(res.scalars().all())
            norm_target = " ".join((patient_name or "").strip().lower().split())
            for rec in candidates:
                norm_existing = " ".join((rec.patient_name or "").strip().lower().split())
                if not norm_target or not norm_existing or norm_target == norm_existing:
                    return rec
            return None

    async def create_booking_record(
        self,
        booking_reference: str,
        session_id: str,
        hospital_id: int,
        branch_id: int,
        specialization_id: int,
        doctor_id: int,
        tenant_id: str = "default",
        patient_name: Optional[str] = None,
        patient_phone: Optional[str] = None,
        patient_age: Optional[int] = None,
        patient_location: Optional[str] = None,
        visit_type: Optional[str] = None,
        preferred_day: Optional[str] = None,
        preferred_date: Optional[str] = None,
        patient_note: Optional[str] = None,
    ) -> BookingRecord:
        async with self.session_factory() as db:
            record = BookingRecord(
                booking_reference=booking_reference,
                session_id=session_id,
                tenant_id=tenant_id or "default",
                hospital_id=hospital_id,
                branch_id=branch_id,
                specialization_id=specialization_id,
                doctor_id=doctor_id,
                patient_name=patient_name,
                patient_phone=patient_phone,
                patient_age=patient_age,
                patient_location=patient_location,
                visit_type=visit_type,
                preferred_day=preferred_day,
                preferred_date=preferred_date,
                patient_note=patient_note,
                status="verified_ready",
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)
            return record

    async def list_bookings_by_session(
        self, session_id: str, tenant_id: Optional[str] = None
    ) -> List[BookingRecord]:
        async with self.session_factory() as db:
            stmt = (
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .where(BookingRecord.session_id == session_id)
                .order_by(BookingRecord.id)
            )
            if tenant_id:
                stmt = stmt.where(BookingRecord.tenant_id == tenant_id)
            res = await db.execute(stmt)
            return list(res.scalars().all())

    async def list_bookings(
        self,
        session_id: Optional[str] = None,
        tenant_id: Optional[str] = "default",
        limit: int = 50,
    ) -> List[BookingRecord]:
        async with self.session_factory() as db:
            stmt = (
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .order_by(BookingRecord.id.desc())
                .limit(limit)
            )
            if session_id:
                stmt = stmt.where(BookingRecord.session_id == session_id)
            if tenant_id:
                stmt = stmt.where(BookingRecord.tenant_id == tenant_id)
            res = await db.execute(stmt)
            return list(res.scalars().all())

    async def get_booking_by_reference(self, booking_reference: str) -> Optional[BookingRecord]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .where(BookingRecord.booking_reference == booking_reference)
            )
            return res.scalar_one_or_none()

    async def update_booking(
        self,
        booking_reference: str,
        preferred_day: Optional[str] = None,
        preferred_date: Optional[str] = None,
        patient_phone: Optional[str] = None,
        visit_type: Optional[str] = None,
        tenant_id: Optional[str] = "default",
    ) -> Optional[BookingRecord]:
        async with self.session_factory() as db:
            stmt = (
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .where(BookingRecord.booking_reference == booking_reference)
            )
            if tenant_id:
                stmt = stmt.where(BookingRecord.tenant_id == tenant_id)
            res = await db.execute(stmt)
            record = res.scalar_one_or_none()
            if record is None:
                return None
            if record.status == "cancelled":
                raise ValueError("ALREADY_CANCELLED")
            if not self.can_modify_booking(record.preferred_date, min_days=2):
                raise ValueError("POLICY_48H")
            if preferred_date is not None and not self.can_modify_booking(preferred_date, min_days=2):
                raise ValueError("NEW_DATE_TOO_SOON")

            doc_days = list(record.doctor.available_days or []) if record.doctor else []
            derived_day: Optional[str] = None
            if preferred_date is not None and preferred_date.strip():
                try:
                    derived_day = date.fromisoformat(preferred_date.strip()).strftime("%A")
                except ValueError as exc:
                    raise ValueError("INVALID_DATE") from exc
                if doc_days and derived_day not in doc_days:
                    raise ValueError("DOCTOR_UNAVAILABLE_DAY")

            effective_day = derived_day or (
                preferred_day.strip() if preferred_day is not None and preferred_day.strip() else None
            )
            if effective_day and doc_days and effective_day not in doc_days:
                raise ValueError("DOCTOR_UNAVAILABLE_DAY")

            normalized_phone: Optional[str] = None
            if patient_phone is not None and patient_phone.strip():
                ascii_phone = patient_phone.strip().translate(_ARABIC_DIGITS_MAP)
                cleaned_phone = re.sub(r"[\s\-().]", "", ascii_phone)
                if cleaned_phone.startswith("00"):
                    cleaned_phone = f"+{cleaned_phone[2:]}"
                if cleaned_phone.startswith("+200") and len(cleaned_phone) == 14:
                    cleaned_phone = f"+20{cleaned_phone[4:]}"
                elif cleaned_phone.startswith("+9660") and len(cleaned_phone) == 14:
                    cleaned_phone = f"+966{cleaned_phone[5:]}"
                if not _EGYPT_SAUDI_MOBILE_RE.match(cleaned_phone):
                    raise ValueError("INVALID_PHONE")
                normalized_phone = cleaned_phone

            if effective_day is not None:
                record.preferred_day = effective_day
            if preferred_date is not None and preferred_date.strip():
                record.preferred_date = preferred_date.strip()
            if normalized_phone is not None:
                record.patient_phone = normalized_phone
            if visit_type is not None and visit_type.strip():
                record.visit_type = visit_type.strip()

            await db.commit()
            await db.refresh(record)
            return record

    async def cancel_booking(
        self,
        booking_reference: str,
        tenant_id: Optional[str] = "default",
    ) -> Optional[BookingRecord]:
        async with self.session_factory() as db:
            stmt = (
                sa.select(BookingRecord)
                .options(
                    selectinload(BookingRecord.hospital),
                    selectinload(BookingRecord.branch),
                    selectinload(BookingRecord.specialization),
                    selectinload(BookingRecord.doctor),
                )
                .where(BookingRecord.booking_reference == booking_reference)
            )
            if tenant_id:
                stmt = stmt.where(BookingRecord.tenant_id == tenant_id)
            res = await db.execute(stmt)
            record = res.scalar_one_or_none()
            if record is None:
                return None
            if record.status == "cancelled":
                return record
            if not self.can_modify_booking(record.preferred_date, min_days=2):
                raise ValueError("POLICY_48H")
            record.status = "cancelled"
            await db.commit()
            await db.refresh(record)
            return record
