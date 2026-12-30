import logging
import uuid
from typing import List, Optional

from controllers.BaseController import BaseController
from controllers.process.ChunkBuilder import KBChunk
from models.db_schemes.rag import RetrievedDocument
from stores.llm.LLMEnums import DocumentTypeEnum
from stores.llm.providers.LocalFastEmbedProvider import infer_embedding_size

logger = logging.getLogger("dms_medical.nlp")


class NLPController(BaseController):
    """Coordinates vector indexing and semantic retrieval against the hospital Medical KB."""

    DEFAULT_COLLECTION = "medical_knowledge_base"

    def __init__(
        self,
        vectordb_client,
        embedding_client,
        generation_client=None,
        template_parser=None,
    ):
        super().__init__()
        self.vectordb_client = vectordb_client
        self.embedding_client = embedding_client
        self.generation_client = generation_client
        self.template_parser = template_parser

    def index_kb_chunks(
        self,
        chunks: List[KBChunk],
        collection_name: str = DEFAULT_COLLECTION,
        do_reset: bool = False,
        embed_model: Optional[str] = None,
    ) -> int:
        if not chunks:
            return 0

        target_model = embed_model or getattr(self.embedding_client, "embedding_model_id", None)

        texts = [c.text for c in chunks]
        metadata = [c.metadata for c in chunks]
        record_ids = [
            str(
                uuid.uuid5(
                    uuid.NAMESPACE_OID,
                    f"{c.metadata.get('source', '')}:{idx}:{c.text[:80]}",
                )
            )
            for idx, c in enumerate(chunks)
        ]

        vectors = self.embedding_client.embed_text(
            text=texts,
            document_type=DocumentTypeEnum.DOCUMENT.value,
            model_id=target_model,
        )
        if not vectors or not vectors[0]:
            return 0

        embedding_size = len(vectors[0]) or infer_embedding_size(
            target_model, getattr(self.embedding_client, "embedding_size", 384) or 384
        )

        self.vectordb_client.create_collection(
            collection_name=collection_name,
            embedding_size=embedding_size,
            do_reset=do_reset,
        )

        ok = self.vectordb_client.insert_many(
            collection_name=collection_name,
            texts=texts,
            vectors=vectors,
            metadata=metadata,
            record_ids=record_ids,
        )
        return len(chunks) if ok else 0

    def search_medical_kb(
        self,
        query: str,
        limit: int = 4,
        collection_name: str = DEFAULT_COLLECTION,
        score_threshold: Optional[float] = 0.25,
        embed_model: Optional[str] = None,
    ) -> List[RetrievedDocument]:
        if not query or not query.strip():
            return []

        target_model = embed_model or getattr(self.embedding_client, "embedding_model_id", None)
        vector = self.embedding_client.embed_text(
            text=query,
            document_type=DocumentTypeEnum.QUERY.value,
            model_id=target_model,
        )
        if not vector:
            return []

        return self.vectordb_client.search_by_vector(
            collection_name=collection_name,
            vector=vector,
            limit=limit,
            score_threshold=score_threshold,
        )
