# DMS AI-Powered Medical Chatbot — Backend (`NileCare Medical Group`)

> **Live Demo (Vercel):** [https://dms-medical-chatbot-frontend.vercel.app](https://dms-medical-chatbot-frontend.vercel.app)  
> **Frontend Repository:** [dms-medical-chatbot-frontend](https://github.com/Eslam-Ashraf-Elsawy/dms-medical-chatbot-frontend)

Bilingual (**Arabic & English**, including Egyptian & Gulf dialects) conversational AI backend for a multi-branch hospital group. Built with **FastAPI**, **SQLAlchemy Async (SQLite / PostgreSQL)**, **Qdrant Vector RAG**, **Provider-Agnostic Local/Cloud LLMs & Embeddings**, **Multi-Backend Voice STT**, **PIN-Protected Multi-Tenant Workspaces**, and a **Deterministic Booking Validation State Machine**.

> **Privacy & Deployment Posture:** Designed **Local-First (On-Premise)** for healthcare environments with strict data residency — runs out-of-the-box on **CPU-only servers** (Ollama + FastEmbed + `faster-whisper int8` + embedded Qdrant + SQLite WAL) and scales seamlessly to **GPU (`cuda`)**, **PostgreSQL**, **Qdrant Server**, or **Cloud Providers** (`Cohere`, `Gemini`, `OpenAI`, `OpenRouter`, `Azure`, `Deepgram`, `Groq`) via `.env` with zero code changes.

---

## 1. Overall Approach & System Design

### Architectural Philosophy: Hybrid Layered Pattern (LLM Semantics + Deterministic Gates)
Rather than relying on unconstrained prompts or brittle regex rules for natural language understanding, the system separates **probabilistic reasoning** from **deterministic clinical & transactional enforcement**:

```mermaid
flowchart TD
    U["Patient Input (Text or Voice Audio)"] --> V{"Voice Endpoint?"}
    V -- Yes --> STT["VoiceController + STTProviderFactory<br/>(faster-whisper / Deepgram / Groq / OpenAI / Gemini)<br/>+ Dynamic DB Domain Prompt"]
    V -- No --> CC
    STT --> CC["ConversationController<br/>(Session Optimistic Locking + Sliding Window Summary)"]

    CC --> IR["IntentRouter (Modular XML Orchestrator)<br/>Zero-Keyword-Override NLU + Dialogue Belief State<br/>+ Global WGS84 Geo-Resolution"]

    IR -- "medical_question" --> RAG["NLPController (3-Layer Guarded RAG)<br/>1. Input Safety Filter<br/>2. Colloquial/MSA Red-Flag Escalation<br/>3. Language-Isolated Qdrant KB Retrieval + Grounded LLM"]
    IR -- "greeting_or_other<br/>(Clarify-Before-Execute)" --> CLR["Conversational Clarifier<br/>Grounded strictly in verified_directory + session_state"]
    IR -- "list_branches / list_specializations /<br/>list_doctors / list_bookings / book_appointment" --> ACT["HospitalActionController<br/>Deterministic SQL Lookup + Haversine Proximity<br/>+ Booking Validation Gate"]

    RAG --> OUT_T["Response Type: text<br/>{ answer: '...' }<br/>Header: X-Response-Type: text"]
    CLR --> OUT_T
    ACT --> OUT_A["Response Type: action<br/>Structured JSON ONLY (no prose mix)<br/>Header: X-Response-Type: action"]
```

### Core Design Guarantees
1. **Strict Text vs. Structured Action Separation (Requirement #4):**
   - **Medical Questions & Clarifications** return `{"answer": "..."}` (`X-Response-Type: text`) with empathetic guidance grounded in `data/medical_kb/*.md` and a natural appointment suggestion.
   - **Action Requests** (`list_branches`, `list_specializations`, `list_doctors`, `book_appointment`, `list_bookings`) return **pure structured JSON** (`X-Response-Type: action`) verified against SQL — never mixed prose.
2. **Same-Language Enforcement (Requirement #2):**
   - `detect_query_language()` detects Arabic vs. English per turn (including mixed medical terminology) and routes both Qdrant metadata filtering (`metadata.lang = "ar" | "en"`) and prompt templates in the user's exact language.
   - *(Note: Sample 1 in the task PDF illustrates an English question with an Arabic sample reply; we strictly follow Functional Requirement #2 by matching the user's language on every turn.)*
3. **Global Geospatial Proximity (Haversine):**
   - When a patient mentions any neighborhood or unlisted city (e.g., *El-Marg*, *Toukh*, *Ramses*, *Al-Baha*), the orchestrator extracts WGS84 coordinates (`user_lat`, `user_lon`, `user_country`) across **any** intent.
   - `DirectoryMatcher.rank_branches_by_proximity()` calculates exact Haversine distance (`km`) against branch coordinates in SQL, highlights the single closest branch (`nearest_branch`) with same-country scoping, and explicitly tells users in uncovered countries (e.g., UAE) before offering the nearest international branch.
4. **Deterministic Booking Validation Gate (FSM Pattern):**
   - No appointment is ever verified (`status: "verified"`) until **all** mandatory hospital intake gates pass deterministically in both `POST /api/v1/chat` (`HospitalActionController`) and `PATCH /api/v1/hospital/bookings/{ref}` (`HospitalModel`):
     - Verified `doctor`, `branch`, and `specialty` exist and match in SQL (single-source-of-truth `BranchSpecialization` pruned strictly from active doctors).
     - `preferred_day` / `preferred_date` is **not in the past** and falls strictly within `doctor.available_days`.
     - `patient_name` (valid 2-word non-numeric full name), `patient_phone` (Arabic-Indic digit normalization + strict Egypt `010/011/012/015` 11-digit / `+20` or Saudi `05[013456789]` 10-digit / `+9665` validation), `patient_age` (1–120, plus **Pediatrics age gate `<= 18`**), and `visit_type` (`first_visit` / `follow_up` / `consultation`).
     - **Idempotent Duplicate Booking Guard:** Submitting the exact same doctor + date + patient phone twice returns the existing verified booking (`duplicate_prevented: true`) instead of creating a duplicate row.
     - Any missing or invalid field returns `status: "needs_clarification"` with `missing_fields`, `validation_errors`, and pre-filled `resolved_slots` (including `doctor_id`, `specialty_id`, `branch_id`, `hospital`, `hospital_id`). *(Note: `BOOKING_REQUIRE_PATIENT_DETAILS=true` by default for hospital intake safety; set to `false` in `.env` if running 1-shot headless booking tests without patient details.)*
   - Modifications and cancellations enforce a **48-hour (`>= 2 days`) policy**, and cancelled bookings are cleanly separated into an archived state (`active_bookings_count` vs. `cancelled_bookings_count`).
5. **Zero-Leakage Multi-Tenant Workspaces (`PIN`-Protected):**
   - Every user/reviewer gets an isolated workspace (`X-Tenant-ID`) backed by a 2-word unique username and a salted PBKDF2-HMAC-SHA256 PIN (`/api/v1/workspace/*`). Both chat sessions (`ChatSession.tenant_id`) and bookings (`BookingRecord.tenant_id`) are strictly tenant-scoped so concurrent users can never view or modify each other's data.
6. **Dual Compute Auto-Resolution (`COMPUTE_MODE=auto|cpu|gpu`):**
   - `src/helpers/compute.py` probes CUDA availability at startup and automatically selects safe models/precisions (`int8` on CPU vs. `float16` on GPU), falling back gracefully on runtime OOM/CUDA errors without HTTP 500s.

---

## 2. AI Models Used & Why

Every AI layer sits behind an abstract **Factory Pattern** (`LLMProviderFactory`, `STTProviderFactory`, `VectorDBProviderFactory`) with isolated per-provider `.env` settings — switching providers requires changing a single backend variable (`GENERATION_BACKEND`, `EMBEDDING_BACKEND`, `STT_BACKEND`).

| Layer | Local On-Premise Default (CPU/GPU) | Supported Cloud Alternatives | Why Chosen |
| :--- | :--- | :--- | :--- |
| **LLM (Routing, Triage RAG & Clarifier)** | **Ollama `gemma3:4b`** (~3.35 GB, fits in 6 GB VRAM or CPU RAM) | **Cohere `command-a-03-2025`**, **Gemini `gemini-2.5-flash`**, **OpenAI `gpt-4o-mini`**, **OpenRouter**, **Azure OpenAI** | `gemma3:4b` was selected after local RTX 3050 6 GB benchmarking (eliminated CJK script drift observed in smaller Qwen models while maintaining strong Arabic/English JSON adherence). Cohere `command-a-03-2025` provides top-tier Arabic dialect reasoning & strict JSON mode when cloud APIs are enabled. |
| **Embeddings (RAG Retrieval)** | **FastEmbed `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`** (384 dims, ~220 MB, ONNX CPU) | **Cohere `embed-multilingual-v3.0`** (1024 dims), **OpenAI / OpenRouter `text-embedding-3-small`** (1536 dims) | Fast, zero-GPU-required ONNX inference with strong Arabic & English cross-lingual recall; automatic Qdrant dimension-mismatch guard prevents corrupted vector searches when switching models. |
| **Speech-to-Text (Voice Input)** | **`faster-whisper`** (`small` `int8` on CPU / `large-v3-turbo` `float16` on GPU) | **Deepgram `nova-3`** (`ar-EG` dialect accuracy), **Groq `whisper-large-v3`**, **OpenAI Whisper**, **Gemini Audio** | Offline CTranslate2 execution supports Egyptian/Gulf Arabic & English on CPU-only servers, enhanced with a dynamically generated hospital-directory vocabulary prompt (`build_domain_stt_prompt`) and optional LLM post-correction. |
| **Vector Store & Relational DB** | **Qdrant Embedded Local** + **SQLite Async (WAL)** | **Qdrant Server** + **PostgreSQL (`asyncpg`)** | Zero external daemon required for instant local/Docker evaluation, with drop-in production profiles in `docker/docker-compose.yml`. |

---

## 3. Prompt Design Strategy

Our prompt engineering follows **Anthropic / OpenAI Production Prompt Architecture** across five pillars:

1. **Single-Role Isolation (3 Specialized Prompts instead of 1 Monolith):**
   - **Orchestrator Prompt (`src/controllers/IntentRouter.py`):** Outputs strict JSON (`response_format={"type": "json_object"}`) for intent classification, slot extraction, WGS84 geocoding, and clinical query rewriting (`standalone_query`). Never writes patient-facing prose.
   - **Clinical Triage RAG Prompt (`src/stores/llm/templates/locales/{ar,en}/medical.py`):** Grounded exclusively in language-filtered Qdrant KB chunks, branch-scoped verified physicians, and dynamic emergency red-flag instructions (`123` Egypt / `997` KSA). Prohibits definitive diagnoses or medication prescriptions.
   - **Conversational Clarifier Prompt (`src/controllers/ConversationController.py` — `_handle_greeting_or_recall`):** Answers evaluative/exploratory follow-ups (*"Who is Dr. Majed?"*, *"What is Cairo branch's phone?"*, *"Why did you suggest this doctor?"*) grounded strictly in `<verified_directory>` (including real DB phone numbers, doctor titles, and available days) and `<session_state>`, aligned with the exact mandatory booking contract.
2. **Modular XML Boundaries & Prompt-Injection Defense:**
   - System prompts partition instructions and data with explicit XML sections: `<role>`, `<clarify_vs_execute>`, `<tools>`, `<verified_directory>`, `<session_state>`, `<conversation_summary>`, `<conversation_history>`, `<grounding_rules>`, and `<output_schema>`.
   - Untrusted patient input is always isolated inside `<user_message>...</user_message>` delimiters.
3. **Clarify-Before-Execute vs. Action Execution:**
   - `<clarify_vs_execute>` prevents premature UI card dumps when patients ask evaluative questions (*"Is Dr. X experienced?"*) or ask for a doctor recommendation without sharing their city/branch yet — answering conversationally first and executing structured actions once intent is confirmed.
4. **Dialogue Belief State & Zero-Keyword-Override Canonicalization:**
   - Session state persists `active_country`, `user_location`, `nearest_branch`, `suggested_specialties`, `suggested_doctors`, `last_viewed_doctors`, and `collecting_*` slots so natural pronouns (*"احجزلي معاه"* / *"book with him"*) resolve cleanly across turns.
   - `_canonicalize_entities` **never** overwrites LLM semantic slots with raw-text regex or substring scans — preserving Arabic negation and contrast (*"اللي هيوديني إسكندرية؟ خليني مع د. عمر فاروق"* never hijacks `branch` to Alexandria).
5. **Closed-World Negative Grounding & Prompt-as-Code Testing:**
   - Unlisted cities, doctors, or specialties are extracted verbatim (OOV) and verified against SQL to return structured `*_not_found` or `specialty_unavailable_at_branch` recovery payloads instead of hallucinating substitutes.
   - Prompt contracts and invariants are locked down by **50 automated unit & integration tests** (`pytest`).

---

## 4. Generated Hospital Test Dataset (`NileCare Medical Group`)

All structured hospital data lives in [`data/hospital_seed.json`](data/hospital_seed.json) (seeded idempotently via `src/scripts/seed_and_index.py` with Single-Source-of-Truth pruning so every branch lists **only** specializations with active doctors):

| Branch (`code`) | Country | Verified Phone | Coordinates (Lat, Lon) | Specializations | Active Doctors |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Cairo** (`cairo`) | Egypt | `+20 10 2483 9104` | `30.0561, 31.3372` | 10 | 12 |
| **Alexandria** (`alexandria`) | Egypt | `+20 12 7391 4502` | `31.2156, 29.9461` | 6 | 6 |
| **New Cairo** (`new_cairo`) | Egypt | `+20 15 8420 6719` | `30.0256, 31.4945` | 3 | 3 |
| **Riyadh** (`riyadh`) | Saudi Arabia | `+966 55 482 9103` | `24.7136, 46.6753` | 4 | 5 |
| **Jeddah** (`jeddah`) | Saudi Arabia | `+966 50 714 8239` | `21.5582, 39.1558` | 4 | 4 |
| **Dammam** (`dammam`) | Saudi Arabia | `+966 54 390 6182` | `26.4207, 50.0888` | 4 | 4 |
| **Total** | **2 Countries** | **6 Branches** | **WGS84 Enabled** | **10 Unique** | **34 Doctors** |

**Medical Knowledge Base (`data/medical_kb/` — 9 bilingual EN/AR clinical guides):**
`cardiology_chest_pain.md`, `dermatology_skin_allergy.md`, `gastroenterology_abdominal.md`, `general_triage_and_previsit.md`, `internal_medicine_chronic_care.md`, `neurology_headache_dizziness.md`, `orthopedics_joint_back.md`, `pediatrics_and_ophthalmology.md`, `respiratory_ent_fever.md`.
`ChunkBuilder` splits each guide into pure Arabic (`lang="ar"`) and pure English (`lang="en"`) chunks indexed into Qdrant.

---

## 5. How to Configure & Run

### Option A — Local Development (Windows / Linux / macOS)

```powershell
# 1. Create virtual environment & install dependencies
python -m venv .venv
.\.venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment variables
copy .env.example .env        # Linux/macOS: cp .env.example .env
# Edit .env: choose GENERATION_BACKEND (LOCAL / COHERE / GEMINI / OPENAI / OPENROUTER / AZURE)
# and STT_BACKEND (LOCAL / DEEPGRAM / GROQ / OPENAI / GEMINI)

# 3. (If using Local Ollama) Pull the recommended model
ollama pull gemma3:4b

# 4. Seed hospital database (6 branches, 34 doctors) & index medical KB into Qdrant
python src/scripts/seed_and_index.py

# 5. Start the FastAPI server
cd src
uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```

- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **Health & Active AI Profile:** `http://127.0.0.1:8000/api/v1/health`

### Option B — Docker Compose (CPU-Ready + Isolated Stack `dms-medical-chatbot`)

```bash
cd docker

# Backend only (auto-seeds SQLite + auto-indexes Qdrant KB into persistent /app/storage)
# Works even without a local .env file (env_file is optional); host Ollama is reachable via host.docker.internal:11434
docker compose up --build

# Backend + React Frontend (when dms-medical-chatbot-frontend sits alongside backend)
docker compose --profile fullstack up --build

# Full On-Premise stack with containerized Ollama + Qdrant Server + PostgreSQL
# (set DOCKER_LOCAL_API_URL=http://ollama:11434/v1 when using the bundled Ollama service)
docker compose --profile local-llm --profile qdrant-server --profile postgres up --build
```

---

## 6. Key API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Runtime compute mode (`cpu`/`cuda`), active LLM/Embedding/STT models & health |
| `POST` | `/api/v1/chat` | Core bilingual chat endpoint (`X-Response-Type: text\|action`, `X-Intent`, `X-Language`) |
| `POST` | `/api/v1/voice/transcribe` | Transcribe uploaded Arabic/English audio (`{"text_transcribed": "..."}`) |
| `POST` | `/api/v1/chat/voice` | End-to-end voice upload -> transcription -> medical triage or structured action |
| `GET` | `/api/v1/hospital` | Full hospital directory (branches, specializations, doctors) |
| `GET` | `/api/v1/hospital/branches` | Hospital branches with country, coordinates, address, phone |
| `GET` | `/api/v1/hospital/specializations` | Specializations (optionally filtered by `?branch=`) |
| `GET` | `/api/v1/hospital/doctors` | Doctors (filtered by `?branch=` and/or `?specialty=`) |
| `GET` | `/api/v1/hospital/bookings` | List bookings (filterable by `?session_id=`) |
| `PATCH` | `/api/v1/hospital/bookings/{ref}` | Reschedule/update booking (enforces 48h rule, doctor schedule & mobile format) |
| `POST` | `/api/v1/hospital/bookings/{ref}/cancel` | Cancel booking (enforces 48h policy; preserves audit record) |
| `GET` / `PATCH` / `DELETE` | `/api/v1/sessions` & `/api/v1/sessions/{id}` | Persistent multi-turn session history, custom titles & sliding-window summary |
| `POST` / `GET` / `PATCH` | `/api/v1/workspace/{register,login,me,profile,change-pin}` | PIN-protected multi-tenant workspace accounts (PBKDF2-HMAC-SHA256) |

---

## 7. Example Conversations & Verification

- **End-to-End Example Conversations:** See [`examples/SAMPLE_CONVERSATIONS.md`](examples/SAMPLE_CONVERSATIONS.md) and [`examples/sample_conversations.json`](examples/sample_conversations.json) covering:
  1. Multi-turn bilingual medical triage (Arabic & English) with geospatial proximity -> Booking Validation Gate -> verified booking JSON.
  2. Hospital directory lookups (`list_doctors`, `list_specializations`, `list_branches` nearest-branch Haversine, and `specialty_unavailable_at_branch` recovery).
  3. Voice input transcription (`/api/v1/voice/transcribe` & `/api/v1/chat/voice`) processed end-to-end.
- **Automated Quality Checks:**
  ```powershell
  python -m ruff check src tests
  python -m pytest -v
  ```
  All **50 unit & integration tests** cover database seeding, bilingual RAG isolation, red-flag guardrails, Zero-Keyword-Override routing, geospatial ranking, Booking Validation Gate (creation + reschedule + cancellation), multi-STT providers, and provider error resilience.
