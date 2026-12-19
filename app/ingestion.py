"""Core document ingestion pipeline: PDF, DOCX, TXT, MD, and PPTX extraction, chunking, FAISS indexing, and deletion."""

import asyncio
import hashlib
import io
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone

import faiss
import numpy as np
from docx import Document as DocxDocument
from fastembed import TextEmbedding
from fastapi import HTTPException, status
from pptx import Presentation
from pypdf import PdfReader

from app.config import get_settings
from app.schemas import DocumentMetadata


@dataclass
class ExtractedSection:
    """Text extracted from a specific page, heading, slide, or logical section."""

    page_or_section: str
    text: str


@dataclass
class DocumentChunk:
    """Single overlapping text chunk with source provenance metadata."""

    chunk_id: str
    document_id: str
    filename: str
    page_or_section: str
    chunk_position: int
    text: str


def extract_pdf(file_bytes: bytes) -> list[ExtractedSection]:
    """Extract text page-by-page from a PDF binary payload."""
    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable PDF file: {exc}",
        ) from exc

    sections: list[ExtractedSection] = []
    for idx, page in enumerate(reader.pages, start=1):
        cleaned = " ".join((page.extract_text() or "").split())
        if cleaned:
            sections.append(ExtractedSection(page_or_section=f"Page {idx}", text=cleaned))

    if not sections:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PDF contains no extractable text (possibly scanned or empty).",
        )
    return sections


def extract_docx(file_bytes: bytes) -> list[ExtractedSection]:
    """Extract paragraphs and tables from a DOCX binary payload."""
    try:
        doc = DocxDocument(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable DOCX file: {exc}",
        ) from exc

    sections: list[ExtractedSection] = []
    current_heading = "Section 1 (Intro)"
    buffer: list[str] = []

    for para in doc.paragraphs:
        text = " ".join(para.text.split())
        if not text:
            continue
        if para.style and para.style.name.startswith("Heading"):
            if buffer:
                sections.append(ExtractedSection(current_heading, "\n".join(buffer)))
                buffer = []
            current_heading = text[:80]
        else:
            buffer.append(text)

    if buffer:
        sections.append(ExtractedSection(current_heading, "\n".join(buffer)))

    for t_idx, table in enumerate(doc.tables, start=1):
        rows = [
            " | ".join(" ".join(cell.text.split()) for cell in row.cells)
            for row in table.rows
        ]
        rows = [r for r in rows if r.replace("|", "").strip()]
        if rows:
            sections.append(ExtractedSection(f"Table {t_idx}", "\n".join(rows)))

    if not sections:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="DOCX file contains no extractable text.",
        )
    return sections


def extract_txt(file_bytes: bytes) -> list[ExtractedSection]:
    """Extract UTF-8 plain text grouped into paragraph blocks."""
    try:
        raw_text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = file_bytes.decode("latin-1", errors="ignore")

    paragraphs = [p.strip() for p in raw_text.split("\n\n") if p.strip()]
    if not paragraphs:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="TXT file contains no extractable text.",
        )

    sections: list[ExtractedSection] = []
    # Group every 4 paragraphs into a logical block for clean citation provenance
    for idx in range(0, len(paragraphs), 4):
        block = "\n".join(" ".join(p.split()) for p in paragraphs[idx : idx + 4])
        sections.append(ExtractedSection(page_or_section=f"Block {idx // 4 + 1}", text=block))
    return sections


def extract_md(file_bytes: bytes) -> list[ExtractedSection]:
    """Extract Markdown content segmented by # headings."""
    try:
        raw_text = file_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = file_bytes.decode("latin-1", errors="ignore")

    sections: list[ExtractedSection] = []
    current_heading = "Overview"
    buffer: list[str] = []

    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            if buffer:
                sections.append(ExtractedSection(current_heading, "\n".join(buffer)))
                buffer = []
            current_heading = stripped.lstrip("#").strip()[:80] or "Section"
        else:
            buffer.append(stripped)

    if buffer:
        sections.append(ExtractedSection(current_heading, "\n".join(buffer)))

    if not sections:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Markdown file contains no extractable text.",
        )
    return sections


def extract_pptx(file_bytes: bytes) -> list[ExtractedSection]:
    """Extract text frames, tables, and speaker notes slide-by-slide from a PPTX file."""
    try:
        prs = Presentation(io.BytesIO(file_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable PPTX file: {exc}",
        ) from exc

    sections: list[ExtractedSection] = []
    for s_idx, slide in enumerate(prs.slides, start=1):
        slide_texts: list[str] = []

        for shape in slide.shapes:
            if shape.has_text_frame:
                txt = " ".join(shape.text_frame.text.split())
                if txt:
                    slide_texts.append(txt)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [" ".join(c.text.split()) for c in row.cells]
                    if any(cells):
                        slide_texts.append(" | ".join(cells))

        # Also capture presenter speaker notes if present
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = " ".join(slide.notes_slide.notes_text_frame.text.split())
            if notes:
                slide_texts.append(f"Speaker Notes: {notes}")

        if slide_texts:
            sections.append(
                ExtractedSection(
                    page_or_section=f"Slide {s_idx}",
                    text="\n".join(slide_texts),
                )
            )

    if not sections:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PPTX file contains no extractable text.",
        )
    return sections


def extract_by_extension(file_ext: str, file_bytes: bytes) -> list[ExtractedSection]:
    """Dispatch binary file bytes to the appropriate parser based on file extension."""
    extractors = {
        ".pdf": extract_pdf,
        ".docx": extract_docx,
        ".txt": extract_txt,
        ".md": extract_md,
        ".pptx": extract_pptx,
    }
    parser = extractors.get(file_ext)
    if parser is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file extension: {file_ext}",
        )
    return parser(file_bytes)


def chunk_sections(
    document_id: str,
    filename: str,
    sections: list[ExtractedSection],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split extracted sections into overlapping, sentence-aware chunks."""
    settings = get_settings()
    size = chunk_size or settings.CHUNK_SIZE
    overlap = chunk_overlap or settings.CHUNK_OVERLAP

    chunks: list[DocumentChunk] = []
    position = 0

    for section in sections:
        text = section.text.strip()
        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + size, text_len)
            if end < text_len:
                period_idx = text.rfind(". ", start + int(size * 0.5), end)
                space_idx = text.rfind(" ", start + int(size * 0.5), end)
                if period_idx != -1:
                    end = period_idx + 1
                elif space_idx != -1:
                    end = space_idx

            slice_text = text[start:end].strip()
            if slice_text:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{document_id}_c{position}",
                        document_id=document_id,
                        filename=filename,
                        page_or_section=section.page_or_section,
                        chunk_position=position,
                        text=slice_text,
                    )
                )
                position += 1

            if end >= text_len:
                break
            start = max(end - overlap, start + 1)

    return chunks


class VectorStoreManager:
    """Manages local FastEmbed embeddings, persistent FAISS index, and document registry."""

    def __init__(self) -> None:
        settings = get_settings()
        os.makedirs(settings.CHROMA_PERSIST_DIR, exist_ok=True)
        self.store_dir = settings.CHROMA_PERSIST_DIR
        self.registry_path = os.path.join(self.store_dir, "registry.json")
        self.chunks_path = os.path.join(self.store_dir, "chunks.json")
        self.index_path = os.path.join(self.store_dir, "faiss.index")

        self.embedder = TextEmbedding(model_name=settings.EMBEDDING_MODEL)
        self.dim = 384
        self.chunks_store: list[dict] = []
        self.index = faiss.IndexFlatIP(self.dim)
        self._load_state()

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        """Embed strings into L2-normalized float32 vectors."""
        raw_vecs = list(self.embedder.embed(texts))
        arr = np.asarray(raw_vecs, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms

    def _load_state(self) -> None:
        if not os.path.exists(self.registry_path):
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump({}, f)
        if os.path.exists(self.chunks_path):
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks_store = json.load(f)
        if os.path.exists(self.index_path) and len(self.chunks_store) > 0:
            self.index = faiss.read_index(self.index_path)

    def _save_state(self, registry: dict[str, dict]) -> None:
        with open(self.registry_path, "w", encoding="utf-8") as f:
            json.dump(registry, f, indent=2, default=str)
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks_store, f, indent=2)
        faiss.write_index(self.index, self.index_path)

    def _load_registry(self) -> dict[str, dict]:
        with open(self.registry_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def count(self) -> int:
        return self.index.ntotal

    def list_documents(self) -> list[DocumentMetadata]:
        registry = self._load_registry()
        return [DocumentMetadata(**meta) for meta in registry.values()]

    async def ingest_document(
        self, filename: str, file_ext: str, file_bytes: bytes
    ) -> DocumentMetadata:
        """Hash, extract, chunk, embed, and store an uploaded document."""
        doc_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        registry = self._load_registry()

        if doc_hash in registry:
            existing = registry[doc_hash]["filename"]
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Duplicate document detected. Already indexed as '{existing}' (id={doc_hash}).",
            )

        sections = await asyncio.to_thread(extract_by_extension, file_ext, file_bytes)
        chunks = chunk_sections(document_id=doc_hash, filename=filename, sections=sections)

        texts = [c.text for c in chunks]
        vectors = await asyncio.to_thread(self.encode_texts, texts)

        try:
            self.index.add(vectors)
            for c, vec in zip(chunks, vectors):
                self.chunks_store.append(
                    {
                        "chunk_id": c.chunk_id,
                        "document_id": c.document_id,
                        "filename": c.filename,
                        "page_or_section": c.page_or_section,
                        "chunk_position": c.chunk_position,
                        "text": c.text,
                        "embedding": vec.tolist(),
                    }
                )
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=f"Vector database write failure: {exc}",
            ) from exc

        doc_meta = DocumentMetadata(
            document_id=doc_hash,
            filename=filename,
            file_type=file_ext,
            chunk_count=len(chunks),
            uploaded_at=datetime.now(timezone.utc),
        )
        registry[doc_hash] = doc_meta.model_dump(mode="json")
        self._save_state(registry)
        return doc_meta

    async def delete_document(self, document_id: str) -> None:
        """Delete a document and purge its vectors from FAISS."""
        registry = self._load_registry()
        if document_id not in registry:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' does not exist.",
            )

        remaining = [ch for ch in self.chunks_store if ch["document_id"] != document_id]
        new_index = faiss.IndexFlatIP(self.dim)
        if remaining:
            vecs = np.asarray([ch["embedding"] for ch in remaining], dtype=np.float32)
            new_index.add(vecs)

        self.chunks_store = remaining
        self.index = new_index
        del registry[document_id]
        self._save_state(registry)


_store_instance: VectorStoreManager | None = None


def get_vector_store() -> VectorStoreManager:
    """Return singleton VectorStoreManager instance."""
    global _store_instance
    if _store_instance is None:
        _store_instance = VectorStoreManager()
    return _store_instance
