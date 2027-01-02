from unittest.mock import MagicMock

import pytest

from controllers.NLPController import NLPController
from controllers.process.ChunkBuilder import ChunkBuilder
from models.database import build_async_engine, build_session_factory
from models.db_schemes import Base
from models.HospitalModel import HospitalModel
from scripts.seed_and_index import load_medical_kb_chunks, seed_hospital_database
from stores.llm.providers.LocalFastEmbedProvider import (
    LocalFastEmbedProvider,
    infer_embedding_size,
)
from stores.vectordb.providers.QdrantDBProvider import QdrantDBProvider


def test_infer_embedding_dimensions():
    assert infer_embedding_size("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2") == 384
    assert infer_embedding_size("BAAI/bge-m3") == 1024
    assert infer_embedding_size("intfloat/multilingual-e5-small") == 384


def test_e5_prefix_preparation():
    docs = ["chest pain guidelines"]
    assert LocalFastEmbedProvider._prepare_e5_prefixes(docs, "intfloat/multilingual-e5-small", "document") == [
        "passage: chest pain guidelines"
    ]
    assert LocalFastEmbedProvider._prepare_e5_prefixes(docs, "intfloat/multilingual-e5-small", "query") == [
        "query: chest pain guidelines"
    ]
    assert LocalFastEmbedProvider._prepare_e5_prefixes(docs, "BAAI/bge-m3", "query") == docs


def test_medical_kb_loading_and_chunking():
    chunks = load_medical_kb_chunks()
    assert len(chunks) >= 16
    sources = {c.metadata.get("source") for c in chunks}
    assert "cardiology_chest_pain.md" in sources
    assert "neurology_headache_dizziness.md" in sources
    assert all(c.text.strip() for c in chunks)

    oversized_md = "# Title\n\n## Big Section\n" + "\n\n".join(["Paragraph " + ("x" * 300) for _ in range(5)])
    split_chunks = ChunkBuilder.split_markdown(oversized_md, source_name="test.md", max_chars=500)
    assert len(split_chunks) > 1
    assert all("[Title > Big Section]" in c.text for c in split_chunks)


@pytest.mark.asyncio
async def test_seed_hospital_database_is_idempotent(tmp_path):
    db_file = tmp_path / "seed_test.db"
    engine = build_async_engine(f"sqlite+aiosqlite:///{db_file.as_posix()}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    session_factory = build_session_factory(engine)

    counts_1 = await seed_hospital_database(session_factory)
    counts_2 = await seed_hospital_database(session_factory)
    assert counts_1 == counts_2
    assert counts_1["branches"] == 6
    assert counts_1["specializations"] == 10
    assert counts_1["doctors"] == 34

    hosp = HospitalModel(session_factory)
    branches = await hosp.list_branches()
    alex = next(b for b in branches if b.code == "alexandria")
    alex_specs = await hosp.list_specializations(branch_id=alex.id)
    alex_spec_names = {s.name_en for s in alex_specs}
    assert {"Cardiology", "Neurology", "Orthopedics", "Dermatology"}.issubset(alex_spec_names)

    riyadh = next(b for b in branches if b.code == "riyadh")
    cardio = next(s for s in alex_specs if s.code == "cardiology")
    riyadh_cardio_docs = await hosp.list_doctors(branch_id=riyadh.id, specialization_id=cardio.id)
    assert {d.name_en for d in riyadh_cardio_docs} == {
        "Dr. Khalid Al-Mansouri",
        "Dr. Layla Nasser",
    }

    # Single Source of Truth: every branch specialization returned by list_specializations has >= 1 active doctor
    for b in branches:
        b_specs = await hosp.list_specializations(branch_id=b.id)
        for sp in b_specs:
            sp_docs = await hosp.list_doctors(branch_id=b.id, specialization_id=sp.id, active_only=True)
            assert len(sp_docs) >= 1, f"Branch {b.code} advertised {sp.code} with 0 doctors"

    await engine.dispose()


def test_qdrant_and_nlp_controller_indexing_and_search(tmp_path):
    qdrant_dir = tmp_path / "qdrant"
    vdb = QdrantDBProvider(db_path=str(qdrant_dir), distance_method="cosine")
    vdb.connect()

    mock_embed = MagicMock()
    mock_embed.embedding_model_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    mock_embed.embedding_size = 4
    mock_embed.embed_text.side_effect = lambda text, **kwargs: (
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
        if isinstance(text, list)
        else [1.0, 0.0, 0.0, 0.0]
    )

    chunks = [
        ChunkBuilder.split_markdown("# Cardiology\n\n## Chest Pain\nSeek emergency care for chest pain.", "c.md")[0],
        ChunkBuilder.split_markdown("# Dermatology\n\n## Skin Rash\nUse fragrance-free moisturizer.", "d.md")[0],
    ]

    nlp = NLPController(vectordb_client=vdb, embedding_client=mock_embed)
    inserted = nlp.index_kb_chunks(chunks, collection_name="test_kb", do_reset=True)
    assert inserted == 2

    results = nlp.search_medical_kb("chest pain", limit=1, collection_name="test_kb", score_threshold=0.5)
    assert len(results) == 1
    assert "chest pain" in results[0].text.lower()

    vdb.disconnect()
