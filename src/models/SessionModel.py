from typing import Any, Dict, List, Optional

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from helpers.exceptions import SessionConflictError
from models.db_schemes import ChatMessage, ChatSession


class SessionModel:
    """Short-lived async data model for multi-turn sessions, sliding-window messages, and slots."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]):
        self.session_factory = session_factory

    async def get_session(
        self,
        session_id: str,
        tenant_id: str = "default",
        channel_type: str = "web",
    ) -> Optional[ChatSession]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatSession).where(
                    ChatSession.session_id == session_id,
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.channel_type == channel_type,
                )
            )
            return res.scalar_one_or_none()

    async def get_or_create_session(
        self,
        session_id: str,
        tenant_id: str = "default",
        channel_type: str = "web",
        title: Optional[str] = None,
    ) -> ChatSession:
        clean_title = (title or "").strip()[:120] or None
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatSession).where(
                    ChatSession.session_id == session_id,
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.channel_type == channel_type,
                )
            )
            session = res.scalar_one_or_none()
            if session is None:
                session = ChatSession(
                    session_id=session_id,
                    tenant_id=tenant_id,
                    channel_type=channel_type,
                    title=clean_title,
                    slots_json={},
                )
                db.add(session)
                await db.commit()
                await db.refresh(session)
            elif clean_title and not session.title:
                session.title = clean_title
                await db.commit()
                await db.refresh(session)
            return session

    async def get_active_messages(self, session_pk: int) -> List[ChatMessage]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatMessage)
                .where(
                    ChatMessage.session_pk == session_pk,
                    ChatMessage.is_archived.is_(False),
                )
                .order_by(ChatMessage.id)
            )
            return list(res.scalars().all())

    async def get_all_messages(self, session_pk: int) -> List[ChatMessage]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatMessage)
                .where(ChatMessage.session_pk == session_pk)
                .order_by(ChatMessage.id)
            )
            return list(res.scalars().all())

    async def append_turn(
        self,
        session_pk: int,
        expected_version: int,
        user_content: str,
        assistant_content: str,
        active_language: str,
        slots_json: Dict[str, Any],
        intent: Optional[str] = None,
        response_type: Optional[str] = None,
        user_metadata: Optional[Dict[str, Any]] = None,
        assistant_metadata: Optional[Dict[str, Any]] = None,
    ) -> ChatSession:
        async with self.session_factory() as db:
            auto_title = " ".join((user_content or "").strip().split())[:64] or None
            res = await db.execute(
                sa.update(ChatSession)
                .where(
                    ChatSession.id == session_pk,
                    ChatSession.version == expected_version,
                )
                .values(
                    active_language=active_language,
                    title=sa.func.coalesce(ChatSession.title, auto_title),
                    slots_json=slots_json,
                    messages_count=ChatSession.messages_count + 2,
                    total_messages_count=ChatSession.total_messages_count + 2,
                    version=ChatSession.version + 1,
                    updated_at=sa.func.now(),
                )
            )
            if res.rowcount == 0:
                raise SessionConflictError(
                    f"Session {session_pk} was modified concurrently. Please retry."
                )

            db.add_all(
                [
                    ChatMessage(
                        session_pk=session_pk,
                        role="user",
                        content=user_content,
                        intent=intent,
                        metadata_json=user_metadata or {},
                    ),
                    ChatMessage(
                        session_pk=session_pk,
                        role="assistant",
                        content=assistant_content,
                        intent=intent,
                        response_type=response_type,
                        metadata_json=assistant_metadata or {},
                    ),
                ]
            )
            await db.commit()

            refreshed = await db.execute(
                sa.select(ChatSession).where(ChatSession.id == session_pk)
            )
            return refreshed.scalar_one()

    async def archive_and_update_summary(
        self,
        session_pk: int,
        new_summary: str,
        keep_last_n: int,
    ) -> None:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatMessage)
                .where(
                    ChatMessage.session_pk == session_pk,
                    ChatMessage.is_archived.is_(False),
                )
                .order_by(ChatMessage.id)
            )
            active = list(res.scalars().all())
            if len(active) <= keep_last_n:
                return

            to_archive_ids = [m.id for m in active[:-keep_last_n]]
            await db.execute(
                sa.update(ChatMessage)
                .where(ChatMessage.id.in_(to_archive_ids))
                .values(is_archived=True)
            )
            await db.execute(
                sa.update(ChatSession)
                .where(ChatSession.id == session_pk)
                .values(
                    summary=new_summary,
                    messages_count=keep_last_n,
                    updated_at=sa.func.now(),
                )
            )
            await db.commit()

    async def list_sessions(
        self, tenant_id: str = "default", channel_type: str = "web"
    ) -> List[ChatSession]:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatSession)
                .where(
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.channel_type == channel_type,
                )
                .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc())
            )
            return list(res.scalars().all())

    async def rename_session(
        self,
        session_id: str,
        new_title: str,
        tenant_id: str = "default",
        channel_type: str = "web",
    ) -> Optional[ChatSession]:
        cleaned = " ".join((new_title or "").strip().split())[:120]
        if not cleaned:
            return None
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatSession).where(
                    ChatSession.session_id == session_id,
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.channel_type == channel_type,
                )
            )
            session = res.scalar_one_or_none()
            if session is None:
                return None
            session.title = cleaned
            await db.commit()
            await db.refresh(session)
            return session

    async def delete_session(
        self,
        session_id: str,
        tenant_id: str = "default",
        channel_type: str = "web",
    ) -> bool:
        async with self.session_factory() as db:
            res = await db.execute(
                sa.select(ChatSession).where(
                    ChatSession.session_id == session_id,
                    ChatSession.tenant_id == tenant_id,
                    ChatSession.channel_type == channel_type,
                )
            )
            session = res.scalar_one_or_none()
            if session is None:
                return False
            await db.delete(session)
            await db.commit()
            return True
