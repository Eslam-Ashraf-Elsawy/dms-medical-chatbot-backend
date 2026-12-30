from stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider
from stores.vectordb.VectorDBEnums import VectorDBEnums


class VectorDBProviderFactory:
    def __init__(self, config):
        self.config = config

    def create(self, provider: str):
        if provider == VectorDBEnums.QDRANT.value:
            return QdrantDBProvider(
                db_path=self.config.resolved_vector_db_path,
                distance_method=self.config.VECTOR_DB_DISTANCE_METHOD,
                timeout=self.config.VECTOR_DB_TIMEOUT_SECONDS,
            )
        return None
