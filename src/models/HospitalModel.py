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

    async def create_booking_record(
        self,
        booking_reference: str,
        session_id: str,
        hospital_id: int,
        branch_id: int,
        specialization_id: int,
        doctor_id: int,
        patient_note: Optional[str] = None,
    ) -> BookingRecord:
        async with self.session_factory() as db:
            record = BookingRecord(
                booking_reference=booking_reference,
                session_id=session_id,
                hospital_id=hospital_id,
                branch_id=branch_id,
                specialization_id=specialization_id,
                doctor_id=doctor_id,
                patient_note=patient_note,
                status="verified_ready",
            )
            db.add(record)
            await db.commit()
            await db.refresh(record)
            return record

    async def list_bookings_by_session(self, session_id: str) -> List[BookingRecord]:
        async with self.session_factory() as db:
            res = await db.execute(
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
            return list(res.scalars().all())
