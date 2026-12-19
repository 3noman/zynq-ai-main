import asyncio
import inspect
import traceback
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, Field

from app.config import get_settings
from app.generation import generate_grounded_answer
from app.ingestion import VectorStoreManager, get_vector_store
from app.schemas import RetrievedChunk

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt", ".md"}

settings = get_settings()

app = FastAPI(title="ZynqAI", version="0.1.0")

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        validation_alias=AliasChoices("query", "question", "message"),
    )
    top_k: int = Field(default=5, ge=1, le=20)
    use_web_search: bool = True


async def _retrieve_chunks(store: VectorStoreManager, query: str, top_k: int) -> list[RetrievedChunk]:
    for name in ("similarity_search", "search", "retrieve", "query", "search_chunks"):
        fn = getattr(store, name, None)
        if callable(fn):
            if inspect.iscoroutinefunction(fn):
                return await fn(query, top_k)
            return await asyncio.to_thread(fn, query, top_k)

    query_vec = None
    if hasattr(store, "encode_texts"):
        vecs = await asyncio.to_thread(store.encode_texts, [query])
        if vecs is not None and len(vecs) > 0:
            query_vec = vecs[0]

    collection = getattr(store, "collection", None) or getattr(store, "_collection", None)
    if collection is not None and hasattr(collection, "query") and query_vec is not None:
        raw = await asyncio.to_thread(
            collection.query,
            query_embeddings=[query_vec],
            n_results=top_k,
        )
        docs = (raw or {}).get("documents") or [[]]
        metas = (raw or {}).get("metadatas") or [[]]
        ids = (raw or {}).get("ids") or [[]]

        chunks: list[RetrievedChunk] = []
        for idx, text in enumerate(docs[0]):
            meta = metas[0][idx] if idx < len(metas[0]) and isinstance(metas[0][idx], dict) else {}
            chunk_id = ids[0][idx] if idx < len(ids[0]) else f"chunk-{idx}"
            chunks.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    document_name=str(meta.get("filename") or meta.get("source") or "document"),
                    text=str(text),
                    score=1.0,
                )
            )
        return chunks

    index = getattr(store, "index", None) or getattr(store, "_index", None)
    records = (
        getattr(store, "chunks", None)
        or getattr(store, "_chunks", None)
        or getattr(store, "metadata", None)
        or getattr(store, "_metadata", None)
    )
    if index is not None and hasattr(index, "search") and records and query_vec is not None:
        import numpy as np

        arr = np.asarray([query_vec], dtype="float32")
        distances, indices = await asyncio.to_thread(index.search, arr, top_k)

        chunks = []
        for rank, i_val in enumerate(indices[0]):
            if i_val < 0 or i_val >= len(records):
                continue
            rec = records[i_val]
            if isinstance(rec, RetrievedChunk):
                chunks.append(rec)
            elif isinstance(rec, dict):
                chunks.append(
                    RetrievedChunk(
                        chunk_id=str(rec.get("chunk_id", i_val)),
                        document_name=str(rec.get("filename") or rec.get("document_name") or "document"),
                        text=str(rec.get("text") or rec.get("content") or ""),
                        score=float(distances[0][rank]),
                    )
                )
        return chunks

    return []


@app.get("/health")
async def health() -> dict[str, Any]:
    store = get_vector_store()
    docs = store.list_documents() if hasattr(store, "list_documents") else []
    return {"status": "ok", "documents": len(docs)}


@app.get("/")
async def index() -> FileResponse:
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_file)


@app.get("/api/documents")
async def list_documents() -> dict[str, Any]:
    store = get_vector_store()
    docs = store.list_documents() if hasattr(store, "list_documents") else []
    return {"documents": docs}


@app.post("/api/documents", status_code=201)
async def upload_document(file: UploadFile = File(...)) -> JSONResponse:
    filename = file.filename or "upload.bin"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    store = get_vector_store()
    try:
        result = await asyncio.wait_for(
            store.ingest_document(filename, ext, content),
            timeout=120,
        )
    except asyncio.TimeoutError:
        raise HTTPException(status_code=504, detail="Document ingestion timed out")
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")

    if hasattr(result, "model_dump"):
        payload_out = result.model_dump(mode="json")
    elif isinstance(result, dict):
        payload_out = result
    else:
        payload_out = {"status": "ok"}

    return JSONResponse(status_code=201, content=payload_out)


@app.post("/api/chat")
async def chat(payload: ChatRequest) -> dict[str, Any]:
    store = get_vector_store()
    try:
        chunks = await _retrieve_chunks(store, payload.query, payload.top_k)
        answer, grounded, citations = await generate_grounded_answer(payload.query, chunks)
        return {
            "answer": answer,
            "grounded": grounded,
            "citations": [
                c.model_dump(mode="json") if hasattr(c, "model_dump") else c
                for c in citations
            ],
        }
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Generation failed: {exc}")
