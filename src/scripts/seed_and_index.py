import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Optional

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import sqlalchemy as sa  # noqa: E402
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker  # noqa: E402

from controllers.NLPController import NLPController  # noqa: E402
from controllers.process.ChunkBuilder import ChunkBuilder, KBChunk  # noqa: E402
from helpers.compute import resolve_compute_profile  # noqa: E402
from helpers.config import PROJECT_ROOT, get_settings  # noqa: E402
from models.database import (  # noqa: E402
    build_async_engine,
    build_session_factory,
    ensure_booking_columns,
)
from models.db_schemes import (  # noqa: E402
    Base,
    Branch,
    BranchSpecialization,
    Doctor,
    HospitalGroup,
    Specialization,
)
from stores.llm.LLMProviderFactory import LLMProviderFactory  # noqa: E402
from stores.vectordb.VectorDBProviderFactory import VectorDBProviderFactory  # noqa: E402

logger = logging.getLogger("dms_medical.seed")


async def seed_hospital_database(
    session_factory: async_sessionmaker[AsyncSession],
    seed_path: Optional[Path] = None,
) -> dict:
    """Idempotently seeds HospitalGroup, Specializations, Branches, and Doctors from JSON."""
    path = seed_path or (PROJECT_ROOT / "data" / "hospital_seed.json")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    counts = {"branches": 0, "specializations": 0, "doctors": 0}

    async with session_factory() as db:
        hg_data = data["hospital_group"]
        res = await db.execute(
            sa.select(HospitalGroup).where(HospitalGroup.code == hg_data["code"])
        )
        hospital = res.scalar_one_or_none()
        if hospital is None:
            hospital = HospitalGroup(**hg_data)
            db.add(hospital)
            await db.flush()

        spec_by_code = {}
        for s_item in data["specializations"]:
            res = await db.execute(
                sa.select(Specialization).where(Specialization.code == s_item["code"])
            )
            spec = res.scalar_one_or_none()
            if spec is None:
                spec = Specialization(
                    code=s_item["code"],
                    name_en=s_item["name_en"],
                    name_ar=s_item["name_ar"],
                    aliases_json=s_item.get("aliases", []),
                )
                db.add(spec)
                await db.flush()
            spec_by_code[spec.code] = spec
            counts["specializations"] += 1

        # Derive offered specializations per branch strictly from active doctors (Single Source of Truth)
        active_specs_by_branch: dict[str, list[str]] = {}
        for d_item in data["doctors"]:
            active_specs_by_branch.setdefault(d_item["branch"], [])
            if d_item["specialization"] not in active_specs_by_branch[d_item["branch"]]:
                active_specs_by_branch[d_item["branch"]].append(d_item["specialization"])

        branch_by_code = {}
        for b_item in data["branches"]:
            res = await db.execute(sa.select(Branch).where(Branch.code == b_item["code"]))
            branch = res.scalar_one_or_none()
            if branch is None:
                branch = Branch(
                    hospital_id=hospital.id,
                    code=b_item["code"],
                    name_en=b_item["name_en"],
                    name_ar=b_item["name_ar"],
                    city_en=b_item["city_en"],
                    city_ar=b_item["city_ar"],
                    country_en=b_item.get("country_en"),
                    country_ar=b_item.get("country_ar"),
                    address_en=b_item["address_en"],
                    address_ar=b_item["address_ar"],
                    phone=b_item.get("phone"),
                    latitude=b_item.get("latitude"),
                    longitude=b_item.get("longitude"),
                    aliases_json=b_item.get("aliases", []),
                    country_aliases_json=b_item.get("country_aliases", []),
                )
                db.add(branch)
                await db.flush()
            else:
                branch.name_en = b_item["name_en"]
                branch.name_ar = b_item["name_ar"]
                branch.city_en = b_item["city_en"]
                branch.city_ar = b_item["city_ar"]
                branch.country_en = b_item.get("country_en")
                branch.country_ar = b_item.get("country_ar")
                branch.address_en = b_item["address_en"]
                branch.address_ar = b_item["address_ar"]
                branch.phone = b_item.get("phone")
                branch.latitude = b_item.get("latitude")
                branch.longitude = b_item.get("longitude")
                branch.aliases_json = b_item.get("aliases", [])
                branch.country_aliases_json = b_item.get("country_aliases", [])
            branch_by_code[branch.code] = branch
            counts["branches"] += 1

            real_spec_codes = active_specs_by_branch.get(b_item["code"]) or b_item.get(
                "specializations", []
            )
            valid_spec_ids = {spec_by_code[c].id for c in real_spec_codes if c in spec_by_code}
            # Prune stale BranchSpecialization rows lacking active doctors
            await db.execute(
                sa.delete(BranchSpecialization).where(
                    BranchSpecialization.branch_id == branch.id,
                    ~BranchSpecialization.specialization_id.in_(valid_spec_ids)
                    if valid_spec_ids
                    else sa.true(),
                )
            )
            for spec_code in real_spec_codes:
                spec = spec_by_code[spec_code]
                link_res = await db.execute(
                    sa.select(BranchSpecialization).where(
                        BranchSpecialization.branch_id == branch.id,
                        BranchSpecialization.specialization_id == spec.id,
                    )
                )
                if link_res.scalar_one_or_none() is None:
                    db.add(
                        BranchSpecialization(
                            branch_id=branch.id, specialization_id=spec.id
                        )
                    )

        for d_item in data["doctors"]:
            res = await db.execute(sa.select(Doctor).where(Doctor.code == d_item["code"]))
            doc = res.scalar_one_or_none()
            if doc is None:
                doc = Doctor(
                    code=d_item["code"],
                    branch_id=branch_by_code[d_item["branch"]].id,
                    specialization_id=spec_by_code[d_item["specialization"]].id,
                    name_en=d_item["name_en"],
                    name_ar=d_item["name_ar"],
                    title_en=d_item.get("title_en"),
                    title_ar=d_item.get("title_ar"),
                    aliases_json=d_item.get("aliases", []),
                    available_days=d_item.get("available_days", []),
                    is_active=True,
                )
                db.add(doc)
            counts["doctors"] += 1

        await db.commit()

    return counts


def load_medical_kb_chunks(kb_dir: Optional[Path] = None) -> list[KBChunk]:
    """Loads and chunks all Markdown files in data/medical_kb/."""
    target_dir = kb_dir or (PROJECT_ROOT / "data" / "medical_kb")
    all_chunks: list[KBChunk] = []
    for md_file in sorted(target_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        all_chunks.extend(ChunkBuilder.split_markdown(content, source_name=md_file.name))
    return all_chunks


def index_medical_knowledge_base(
    vectordb_client,
    embedding_client,
    kb_dir: Optional[Path] = None,
    do_reset: bool = True,
) -> int:
    chunks = load_medical_kb_chunks(kb_dir=kb_dir)
    nlp_controller = NLPController(
        vectordb_client=vectordb_client,
        embedding_client=embedding_client,
    )
    return nlp_controller.index_kb_chunks(chunks=chunks, do_reset=do_reset)


async def run_seed_and_index(do_reset_vectors: bool = True) -> None:
    settings = get_settings()
    compute_profile = resolve_compute_profile(settings)

    engine = build_async_engine(settings.resolved_database_url)
    session_factory = build_session_factory(engine)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await ensure_booking_columns(engine)

    counts = await seed_hospital_database(session_factory)
    logger.info("Hospital DB seeded: %s", counts)

    vectordb_client = VectorDBProviderFactory(settings).create(settings.VECTOR_DB_BACKEND)
    vectordb_client.connect()
    try:
        llm_factory = LLMProviderFactory(settings, compute_profile=compute_profile)
        embedding_client = llm_factory.create(compute_profile.effective_embedding_backend)
        if embedding_client is None:
            raise RuntimeError(
                f"Unsupported or unconfigured EMBEDDING_BACKEND='{compute_profile.effective_embedding_backend}'."
            )
        embedding_client.set_embedding_model(
            model_id=compute_profile.embedding_model_id,
            embedding_size=compute_profile.embedding_model_size,
        )
        indexed = index_medical_knowledge_base(
            vectordb_client=vectordb_client,
            embedding_client=embedding_client,
            do_reset=do_reset_vectors,
        )
        print(f"Seeded DB: {counts} | Indexed Qdrant KB chunks: {indexed}")
    finally:
        vectordb_client.disconnect()
        await engine.dispose()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_seed_and_index())
