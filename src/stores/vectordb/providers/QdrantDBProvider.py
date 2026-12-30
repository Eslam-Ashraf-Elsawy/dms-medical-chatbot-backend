import logging
import os
from typing import List, Optional

from qdrant_client import QdrantClient, models

from models.db_schemes.rag import RetrievedDocument
from stores.vectordb.VectorDBEnums import DistanceMethodEnums
from stores.vectordb.VectorDBInterface import VectorDBInterface

logger = logging.getLogger("dms_medical.vectordb")


class QdrantDBProvider(VectorDBInterface):
    """Qdrant vector store supporting embedded local storage and standalone Qdrant server."""

    def __init__(self, db_path: str, distance_method: str = "cosine", timeout: float = 10.0):
        self.client: Optional[QdrantClient] = None
        self.db_path = db_path
        self.timeout = timeout

        if distance_method == DistanceMethodEnums.DOT.value:
            self.distance_method = models.Distance.DOT
        else:
            self.distance_method = models.Distance.COSINE

    def connect(self):
        if self.db_path and self.db_path.startswith(("http://", "https://")):
            self.client = QdrantClient(url=self.db_path, timeout=self.timeout)
        else:
            if self.db_path and self.db_path != ":memory:":
                os.makedirs(self.db_path, exist_ok=True)
            self.client = QdrantClient(path=self.db_path)

    def disconnect(self):
        if self.client is not None:
            try:
                self.client.close()
            except Exception:
                pass
        self.client = None

    def is_collection_existed(self, collection_name: str) -> bool:
        return self.client.collection_exists(collection_name=collection_name)

    def list_all_collections(self) -> List:
        return self.client.get_collections().collections

    def get_collection_info(self, collection_name: str):
        return self.client.get_collection(collection_name=collection_name)

    def delete_collection(self, collection_name: str):
        if self.is_collection_existed(collection_name=collection_name):
            return self.client.delete_collection(collection_name=collection_name)
        return False

    def create_collection(
        self, collection_name: str, embedding_size: int, do_reset: bool = False
    ) -> bool:
        if do_reset:
            self.delete_collection(collection_name=collection_name)

        if not self.is_collection_existed(collection_name=collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=embedding_size,
                    distance=self.distance_method,
                ),
            )
            return True
        return False

    def insert_one(
        self,
        collection_name: str,
        text: str,
        vector: list,
        metadata: dict = None,
        record_id: str = None,
    ) -> bool:
        if not self.is_collection_existed(collection_name=collection_name):
            logger.error("Cannot insert record into non-existent collection: %s", collection_name)
            return False

        try:
            self.client.upload_points(
                collection_name=collection_name,
                points=[
                    models.PointStruct(
                        id=record_id,
                        vector=vector,
                        payload={"text": text, "metadata": metadata or {}},
                    )
                ],
            )
            return True
        except Exception as exc:
            logger.error("Error inserting point into Qdrant: %s", exc)
            return False

    def insert_many(
        self,
        collection_name: str,
        texts: list,
        vectors: list,
        metadata: list = None,
        record_ids: list = None,
        batch_size: int = 50,
    ) -> bool:
        if metadata is None:
            metadata = [{} for _ in texts]
        if record_ids is None:
            record_ids = list(range(len(texts)))

        for start in range(0, len(texts), batch_size):
            end = start + batch_size
            batch_points = [
                models.PointStruct(
                    id=record_ids[idx],
                    vector=vectors[idx],
                    payload={"text": texts[idx], "metadata": metadata[idx] or {}},
                )
                for idx in range(start, min(end, len(texts)))
            ]
            try:
                self.client.upload_points(
                    collection_name=collection_name,
                    points=batch_points,
                )
            except Exception as exc:
                logger.error("Error inserting batch into Qdrant: %s", exc)
                return False
        return True

    def search_by_vector(
        self,
        collection_name: str,
        vector: list,
        limit: int = 5,
        score_threshold: Optional[float] = None,
    ) -> List[RetrievedDocument]:
        try:
            if not self.is_collection_existed(collection_name=collection_name):
                logger.warning("Collection '%s' does not exist in Qdrant.", collection_name)
                return []

            response = self.client.query_points(
                collection_name=collection_name,
                query=vector,
                limit=limit,
                score_threshold=score_threshold,
            )
            return [
                RetrievedDocument(
                    score=point.score,
                    text=point.payload.get("text", ""),
                    metadata=point.payload.get("metadata", {}),
                )
                for point in response.points
            ]
        except Exception as exc:
            logger.error("Error searching collection '%s': %s", collection_name, exc)
            return []

    def delete_points(self, collection_name: str, record_ids: List[str]):
        if self.client and self.is_collection_existed(collection_name=collection_name):
            try:
                return self.client.delete(
                    collection_name=collection_name,
                    points_selector=models.PointIdsList(points=record_ids),
                )
            except Exception as exc:
                logger.error("Error deleting points from Qdrant: %s", exc)
                return False
        return False
