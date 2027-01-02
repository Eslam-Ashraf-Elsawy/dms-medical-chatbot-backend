from datetime import datetime
from typing import Any, Dict, List, Optional

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base declarative class for all dialect-agnostic ORM models (SQLite & PostgreSQL)."""


class HospitalGroup(Base):
    __tablename__ = "hospital_groups"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    name_en: Mapped[str] = mapped_column(sa.String(200), nullable=False)
    name_ar: Mapped[str] = mapped_column(sa.String(200), nullable=False)
    description_en: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    description_ar: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)

    branches: Mapped[List["Branch"]] = relationship(
        back_populates="hospital", cascade="all, delete-orphan"
    )


class Branch(Base):
    __tablename__ = "branches"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    hospital_id: Mapped[int] = mapped_column(
        sa.ForeignKey("hospital_groups.id", ondelete="CASCADE"), nullable=False
    )
    code: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    name_en: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    name_ar: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    city_en: Mapped[str] = mapped_column(sa.String(100), nullable=False)
    city_ar: Mapped[str] = mapped_column(sa.String(100), nullable=False)
    country_en: Mapped[Optional[str]] = mapped_column(sa.String(100), nullable=True)
    country_ar: Mapped[Optional[str]] = mapped_column(sa.String(100), nullable=True)
    address_en: Mapped[str] = mapped_column(sa.String(300), nullable=False)
    address_ar: Mapped[str] = mapped_column(sa.String(300), nullable=False)
    phone: Mapped[Optional[str]] = mapped_column(sa.String(40), nullable=True)
    latitude: Mapped[Optional[float]] = mapped_column(sa.Float, nullable=True)
    longitude: Mapped[Optional[float]] = mapped_column(sa.Float, nullable=True)
    aliases_json: Mapped[List[str]] = mapped_column(sa.JSON, default=list, nullable=False)
    country_aliases_json: Mapped[List[str]] = mapped_column(sa.JSON, default=list, nullable=False)

    hospital: Mapped["HospitalGroup"] = relationship(back_populates="branches")
    doctors: Mapped[List["Doctor"]] = relationship(
        back_populates="branch", cascade="all, delete-orphan"
    )
    branch_specializations: Mapped[List["BranchSpecialization"]] = relationship(
        back_populates="branch", cascade="all, delete-orphan"
    )


class Specialization(Base):
    __tablename__ = "specializations"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    name_en: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    name_ar: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    aliases_json: Mapped[List[str]] = mapped_column(sa.JSON, default=list, nullable=False)

    doctors: Mapped[List["Doctor"]] = relationship(back_populates="specialization")
    branch_specializations: Mapped[List["BranchSpecialization"]] = relationship(
        back_populates="specialization", cascade="all, delete-orphan"
    )


class BranchSpecialization(Base):
    __tablename__ = "branch_specializations"
    __table_args__ = (
        sa.UniqueConstraint("branch_id", "specialization_id", name="uq_branch_spec"),
    )

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    branch_id: Mapped[int] = mapped_column(
        sa.ForeignKey("branches.id", ondelete="CASCADE"), nullable=False
    )
    specialization_id: Mapped[int] = mapped_column(
        sa.ForeignKey("specializations.id", ondelete="CASCADE"), nullable=False
    )

    branch: Mapped["Branch"] = relationship(back_populates="branch_specializations")
    specialization: Mapped["Specialization"] = relationship(
        back_populates="branch_specializations"
    )


class Doctor(Base):
    __tablename__ = "doctors"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    code: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    branch_id: Mapped[int] = mapped_column(
        sa.ForeignKey("branches.id", ondelete="CASCADE"), nullable=False
    )
    specialization_id: Mapped[int] = mapped_column(
        sa.ForeignKey("specializations.id", ondelete="CASCADE"), nullable=False
    )
    name_en: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    name_ar: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    title_en: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    title_ar: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    aliases_json: Mapped[List[str]] = mapped_column(sa.JSON, default=list, nullable=False)
    available_days: Mapped[List[str]] = mapped_column(sa.JSON, default=list, nullable=False)
    is_active: Mapped[bool] = mapped_column(sa.Boolean, default=True, nullable=False)

    branch: Mapped["Branch"] = relationship(back_populates="doctors")
    specialization: Mapped["Specialization"] = relationship(back_populates="doctors")


class ChatSession(Base):
    """Multi-turn session state with future-ready tenant_id and channel_type isolation hooks."""

    __tablename__ = "chat_sessions"
    __table_args__ = (
        sa.UniqueConstraint(
            "session_id",
            "tenant_id",
            "channel_type",
            name="uq_session_tenant_channel",
        ),
    )

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(sa.String(100), index=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(sa.String(64), default="default", nullable=False)
    channel_type: Mapped[str] = mapped_column(sa.String(32), default="web", nullable=False)
    title: Mapped[Optional[str]] = mapped_column(sa.String(120), nullable=True)
    active_language: Mapped[str] = mapped_column(sa.String(16), default="en", nullable=False)
    slots_json: Mapped[Dict[str, Any]] = mapped_column(sa.JSON, default=dict, nullable=False)
    summary: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    messages_count: Mapped[int] = mapped_column(sa.Integer, default=0, nullable=False)
    total_messages_count: Mapped[int] = mapped_column(sa.Integer, default=0, nullable=False)
    version: Mapped[int] = mapped_column(sa.Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )

    messages: Mapped[List["ChatMessage"]] = relationship(
        back_populates="session",
        cascade="all, delete-orphan",
        order_by="ChatMessage.id",
    )


class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    session_pk: Mapped[int] = mapped_column(
        sa.ForeignKey("chat_sessions.id", ondelete="CASCADE"), index=True, nullable=False
    )
    role: Mapped[str] = mapped_column(sa.String(32), nullable=False)
    content: Mapped[str] = mapped_column(sa.Text, nullable=False)
    intent: Mapped[Optional[str]] = mapped_column(sa.String(64), nullable=True)
    response_type: Mapped[Optional[str]] = mapped_column(sa.String(32), nullable=True)
    is_archived: Mapped[bool] = mapped_column(sa.Boolean, default=False, nullable=False)
    metadata_json: Mapped[Dict[str, Any]] = mapped_column(
        sa.JSON, default=dict, nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )

    session: Mapped["ChatSession"] = relationship(back_populates="messages")


class BookingRecord(Base):
    __tablename__ = "booking_records"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    booking_reference: Mapped[str] = mapped_column(sa.String(64), unique=True, nullable=False)
    session_id: Mapped[str] = mapped_column(sa.String(100), index=True, nullable=False)
    tenant_id: Mapped[str] = mapped_column(
        sa.String(64), default="default", index=True, nullable=False
    )
    hospital_id: Mapped[int] = mapped_column(
        sa.ForeignKey("hospital_groups.id", ondelete="RESTRICT"), nullable=False
    )
    branch_id: Mapped[int] = mapped_column(
        sa.ForeignKey("branches.id", ondelete="RESTRICT"), nullable=False
    )
    specialization_id: Mapped[int] = mapped_column(
        sa.ForeignKey("specializations.id", ondelete="RESTRICT"), nullable=False
    )
    doctor_id: Mapped[int] = mapped_column(
        sa.ForeignKey("doctors.id", ondelete="RESTRICT"), nullable=False
    )
    patient_name: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    patient_phone: Mapped[Optional[str]] = mapped_column(sa.String(40), nullable=True)
    patient_age: Mapped[Optional[int]] = mapped_column(sa.Integer, nullable=True)
    patient_location: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    visit_type: Mapped[Optional[str]] = mapped_column(sa.String(32), nullable=True)
    preferred_day: Mapped[Optional[str]] = mapped_column(sa.String(40), nullable=True)
    preferred_date: Mapped[Optional[str]] = mapped_column(sa.String(20), nullable=True)
    patient_note: Mapped[Optional[str]] = mapped_column(sa.Text, nullable=True)
    status: Mapped[str] = mapped_column(sa.String(32), default="verified_ready", nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )

    hospital: Mapped["HospitalGroup"] = relationship()
    branch: Mapped["Branch"] = relationship()
    specialization: Mapped["Specialization"] = relationship()
    doctor: Mapped["Doctor"] = relationship()


class WorkspaceAccount(Base):
    """Lightweight reviewer/patient workspace identity protected by a salted PIN hash."""

    __tablename__ = "workspace_accounts"

    id: Mapped[int] = mapped_column(sa.Integer, primary_key=True, autoincrement=True)
    normalized_name: Mapped[str] = mapped_column(
        sa.String(150), unique=True, index=True, nullable=False
    )
    display_name: Mapped[str] = mapped_column(sa.String(150), nullable=False)
    pin_hash: Mapped[str] = mapped_column(sa.String(128), nullable=False)
    tenant_id: Mapped[str] = mapped_column(sa.String(64), unique=True, index=True, nullable=False)
    email: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    phone: Mapped[Optional[str]] = mapped_column(sa.String(40), nullable=True)
    age: Mapped[Optional[str]] = mapped_column(sa.String(10), nullable=True)
    location: Mapped[Optional[str]] = mapped_column(sa.String(150), nullable=True)
    visit_type: Mapped[Optional[str]] = mapped_column(sa.String(32), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )
