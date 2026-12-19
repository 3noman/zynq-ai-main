# AI Usage & Prompt Transparency Log — ZynqAI

This file records the core prompts used to build, structure, test, style, document, and deploy **ZynqAI** in the direct, practical phrasing style used during development. All code, configurations, and outputs were reviewed, tested, and verified by the developer.

---

## 1. Project Architecture & Config
- "set up a modular Python project for ZynqAI with FastAPI and Pydantic"
- "split config, schemas, ingestion, generation, guardrails, and routes into separate files"
- "load env vars and `.env` settings cleanly with Pydantic settings"
- "add structured logging with request IDs and timing for API calls"

---

## 2. API Endpoints & Schemas
- "create `/health`, `/api/documents`, and `/api/ask` endpoints in FastAPI"
- "define Pydantic request and response models for uploads, questions, citations, and errors"
- "add endpoint to list and delete indexed documents cleanly"
- "serve the frontend files directly from FastAPI"

---

## 3. Ingestion, Chunking & Local Vector Store
- "parse `.pdf`, `.docx`, `.txt`, `.md`, and `.pptx` files and extract text with page, section, or slide info"
- "chunk extracted text with overlap and keep source and chunk IDs"
- "generate local embeddings with FastEmbed (`BAAI/bge-small-en-v1.5`)"
- "store vectors in FAISS locally instead of using a remote vector DB"
- "save and reload `faiss.index`, `chunks.json`, and `registry.json` from disk"

---

## 4. Retrieval, Grounded Answers & Citations
- "retrieve top matching chunks from FAISS with similarity scores"
- "answer questions only from retrieved chunks and include citations with filename, page/section/slide, and chunk ID"
- "return a clear refusal or low-evidence warning when the answer is not in the uploaded docs"
- "connect to an OpenAI-compatible chat completions endpoint with configurable model and base URL"

---

## 5. Guardrails & Safety
- "validate uploaded file types and max file size before indexing"
- "block empty, invalid, or prompt injection queries"
- "filter off-topic prompts and mask sensitive tokens in responses"
- "verify that citations match actual retrieved chunks"

---

## 6. Tests & Evaluation
- "write tests for ingestion, chunking, FAISS search, guardrails, and API routes"
- "create an eval script to test answer grounding, citations, and refusal on unanswerable questions"
- "add sample test files and check retrieval quality across queries"

---

## 7. Frontend UI
- "build a clean HTML, CSS, and vanilla JS frontend for ZynqAI"
- "add document upload, document list, and question input to the UI"
- "show citations, similarity scores, and expandable chunks under answers"
- "style loading states, errors, and empty states cleanly"

---

## 8. README & Railway Deployment
- "write a `README.md` with features, project structure, local setup, and env vars"
- "create `Procfile` and `railway.json` to run Uvicorn on `$PORT` with `/health` check"
- "configure env vars (`LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL`, `CHROMA_PERSIST_DIR`) and mount a volume at `/app/data/chroma` on Railway"
