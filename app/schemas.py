"""Pydantic request, response, and error schemas for ZynqAI.

Defines strict data validation contracts for document ingestion, question
answering, verified citations, retrieved chunk inspection, and HTTP errors.
"""

from datetime import datetime
from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata stored and returned for every uploaded document."""

    document_id: str = Field(..., description="Unique SHA-256 prefix identifier")
    filename: str = Field(..., description="Original uploaded filename")
    file_type: str = Field(..., description="Validated file extension (.pdf or .docx)")
    chunk_count: int = Field(..., description="Total number of chunks indexed in vector DB")
    uploaded_at: datetime = Field(..., description="UTC timestamp when document was ingested")


class DocumentListResponse(BaseModel):
    """Response wrapper listing all currently indexed documents."""

    total: int = Field(..., description="Total count of indexed documents")
    documents: list[DocumentMetadata] = Field(..., description="List of document records")


class QuestionRequest(BaseModel):
    """Payload submitted by a user asking a question over uploaded documents."""

    question: str = Field(
        ...,
        description="Natural language question about the uploaded documents",
        examples=["What are the core requirements for the RAG evaluation?"],
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=15,
        description="Optional override for how many top chunks to retrieve (1 to 15)",
    )


class RetrievedChunk(BaseModel):
    """Represents a single retrieved passage with source metadata and similarity score."""

    chunk_id: str = Field(..., description="Unique chunk identifier (e.g., <doc_id>_c0)")
    document_id: str = Field(..., description="Parent document ID")
    filename: str = Field(..., description="Source file name")
    page_or_section: str = Field(..., description="Page number (PDF) or heading/table (DOCX)")
    chunk_position: int = Field(..., description="0-based sequential index of chunk in document")
    similarity_score: float = Field(..., ge=0.0, le=1.0, description="Cosine similarity (0 to 1)")
    text: str = Field(..., description="Extracted text content of this chunk")


class Citation(BaseModel):
    """Verified source citation guaranteed to match an actually retrieved chunk."""

    chunk_id: str = Field(..., description="ID of the cited retrieved chunk")
    filename: str = Field(..., description="Name of the cited source file")
    page_or_section: str = Field(..., description="Page or section where the evidence appears")
    chunk_position: int = Field(..., description="Chunk position index inside the document")


class AnswerResponse(BaseModel):
    """Complete answer payload returned by POST /api/ask."""

    request_id: str = Field(..., description="Unique trace ID for request logging")
    question: str = Field(..., description="Sanitized user question")
    answer: str = Field(..., description="Grounded answer or explicit refusal message")
    is_grounded: bool = Field(
        ..., description="True if supported by retrieved documents; False if refused"
    )
    citations: list[Citation] = Field(..., description="Verified citations used in the answer")
    retrieved_count: int = Field(..., description="Total chunks passing similarity threshold")
    retrieved_chunks: list[RetrievedChunk] = Field(
        ..., description="Actual retrieved passages with similarity scores"
    )
    latency_ms: float = Field(..., description="End-to-end processing time in milliseconds")


class ErrorResponse(BaseModel):
    """Uniform JSON error structure returned across all HTTP error status codes."""

    error: str = Field(..., description="Machine-readable HTTP error code (e.g., HTTP_409)")
    detail: str = Field(..., description="Clear human-readable explanation of the error")
    request_id: str | None = Field(default=None, description="Request ID for debugging")
