<<<<<<< HEAD
# ZynqAI

A grounded document question-answering assistant built with **FastAPI**, **FastEmbed** (`BAAI/bge-small-en-v1.5`), **FAISS**, and an OpenAI-compatible LLM endpoint. ZynqAI indexes uploaded files locally and returns answers backed by source citations and retrieved chunks.

## Features
- **Multi-Format Ingestion:** Parses `.pdf`, `.docx`, `.txt`, `.md`, and `.pptx` files into indexed chunks.
- **Local Embeddings & Vector Search:** Generates 384-dimensional normalized embeddings via FastEmbed and indexes vectors using FAISS (`IndexFlatIP`).
- **Local Disk Persistence:** Stores `faiss.index`, `chunks.json`, and `registry.json` inside `CHROMA_PERSIST_DIR` (default `./data/chroma`).
- **Grounded Answers & Citations:** Returns citations (filename, page/section/slide, chunk ID), similarity scores, and explicit refusal or low-evidence warnings when documents do not support an answer.
- **Input & Output Guardrails:** Validates file size/extension and queries, filters injection/off-topic patterns, redacts sensitive tokens, and checks citations.

## Project Structure
- `app/main.py` — FastAPI routes (`/health`, `/api/documents`, `/api/ask`), static UI mount, and request logging.
- `app/config.py` — Environment and `.env` configuration settings.
- `app/schemas.py` — Pydantic request and response models.
- `app/ingestion.py` — Document parsing, chunking, FastEmbed vector generation, and FAISS/JSON persistence.
- `app/generation.py` — LLM client calls, prompt grounding, and retries.
- `app/guardrails.py` — Input/output validation and safety checks.
- `frontend/` — Browser interface (`index.html`, `style.css`).
- `Procfile` & `railway.json` — Railway start command and healthcheck configuration.

## Local Setup
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
=======
# zynq-ai-main
>>>>>>> origin/main
