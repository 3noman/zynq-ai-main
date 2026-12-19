"""Semantic retrieval and similarity filtering over indexed document chunks."""

import asyncio
from fastapi import HTTPException, status
from app.config import get_settings
from app.ingestion import get_vector_store
from app.schemas import RetrievedChunk


async def retrieve_relevant_chunks(
    question: str,
    top_k: int | None = None,
    similarity_threshold: float | None = None,
) -> list[RetrievedChunk]:
    """Embed query and return top-k chunks exceeding the cosine similarity threshold."""
    settings = get_settings()
    store = get_vector_store()

    k = top_k or settings.TOP_K
    threshold = (
        similarity_threshold
        if similarity_threshold is not None
        else settings.SIMILARITY_THRESHOLD
    )

    total_vectors = store.count()
    if total_vectors == 0:
        return []

    effective_k = min(k, total_vectors)
    q_vec = await asyncio.to_thread(store.encode_texts, [question])

    try:
        scores, indices = store.index.search(q_vec, effective_k)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Vector database query failed: {exc}",
        ) from exc

    retrieved: list[RetrievedChunk] = []
    for raw_score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(store.chunks_store):
            continue
        similarity = round(max(0.0, min(1.0, float(raw_score))), 4)
        if similarity >= threshold:
            meta = store.chunks_store[idx]
            retrieved.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    document_id=meta["document_id"],
                    filename=meta["filename"],
                    page_or_section=meta["page_or_section"],
                    chunk_position=int(meta["chunk_position"]),
                    similarity_score=similarity,
                    text=meta["text"],
                )
            )

    return retrieved
