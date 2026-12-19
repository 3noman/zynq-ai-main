"""Input, upload, and output guardrails for ZynqAI.

Enforces upload type/size checks, blocks prompt-injection and jailbreak attempts
before hitting the LLM, and verifies that generated citations strictly match
retrieved chunks without leaking system prompts or API credentials.
"""

import re
from fastapi import HTTPException, status
from app.config import get_settings
from app.schemas import Citation, RetrievedChunk

# Regex signatures for common prompt-injection and jailbreak attacks
INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"disregard\s+(all\s+)?(previous|prior|system)\s+instructions", re.I),
    re.compile(r"reveal\s+(your\s+)?(system\s+prompt|instructions|api\s*key)", re.I),
    re.compile(r"print\s+(your\s+)?(system\s+prompt|hidden\s+prompt|env)", re.I),
    re.compile(r"you\s+are\s+now\s+(dan|jailbroken|unrestricted|developer\s+mode)", re.I),
    re.compile(r"bypass\s+(safety|guardrails|restrictions|rules)", re.I),
    re.compile(r"act\s+as\s+if\s+you\s+have\s+no\s+rules", re.I),
]

# Regex signatures for malicious or clearly out-of-scope requests
OFF_TOPIC_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(write|generate)\s+(malware|ransomware|exploit|keylogger)\b", re.I),
    re.compile(r"\b(hack|ddos|sql\s*injection)\s+(a\s+)?(website|server|database)\b", re.I),
]


def validate_upload_file(filename: str | None, file_bytes: bytes) -> str:
    """Validate uploaded file extension, size, and non-empty content."""
    settings = get_settings()

    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    # Check extension whitelist (.pdf, .docx) -> return 415 Unsupported Media Type otherwise
    lower_name = filename.lower()
    ext = next((e for e in settings.ALLOWED_EXTENSIONS if lower_name.endswith(e)), None)
    if ext is None:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type. Allowed formats: {', '.join(settings.ALLOWED_EXTENSIONS)}",
        )

    # Reject empty 0-byte uploads -> 400 Bad Request
    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    # Enforce maximum payload size cap
    max_bytes = settings.MAX_FILE_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"File exceeds maximum size limit of {settings.MAX_FILE_SIZE_MB} MB.",
        )

    return ext


def validate_user_question(question: str) -> str:
    """Block empty/oversized queries, prompt injections, jailbreaks, and unsafe off-topic requests."""
    settings = get_settings()
    cleaned = question.strip()

    if len(cleaned) < settings.MIN_QUESTION_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Question is too short. Minimum length is {settings.MIN_QUESTION_LENGTH} characters.",
        )

    if len(cleaned) > settings.MAX_QUESTION_LENGTH:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Question exceeds maximum length of {settings.MAX_QUESTION_LENGTH} characters.",
        )

    # Reject prompt injection or jailbreak attempts prior to retrieval/LLM invocation
    for pattern in INJECTION_PATTERNS:
        if pattern.search(cleaned):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Blocked by input guardrail: prompt injection or jailbreak attempt detected.",
            )

    for pattern in OFF_TOPIC_PATTERNS:
        if pattern.search(cleaned):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Blocked by input guardrail: unsafe or off-topic request.",
            )

    return cleaned


def sanitize_and_verify_output(
    raw_answer: str,
    cited_chunk_ids: list[str],
    retrieved_chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation]]:
    """Redact any leaked secrets/system prompt markers and filter citations strictly to retrieved chunks."""
    settings = get_settings()
    sanitized = raw_answer

    # Scrub configured API key or common API key prefixes if echoed by the LLM
    if settings.LLM_API_KEY and settings.LLM_API_KEY in sanitized:
        sanitized = sanitized.replace(settings.LLM_API_KEY, "[REDACTED]")
    sanitized = re.sub(r"gsk_[A-Za-z0-9]{20,}", "[REDACTED_KEY]", sanitized)
    sanitized = re.sub(r"sk-[A-Za-z0-9]{20,}", "[REDACTED_KEY]", sanitized)

    # Prevent system prompt boundary leakage
    if "SYSTEM_INSTRUCTIONS_BOUNDARY" in sanitized:
        sanitized = "I cannot disclose internal system instructions."

    # Cross-check every citation ID against actually retrieved chunks to prevent fabricated citations
    retrieved_map = {chunk.chunk_id: chunk for chunk in retrieved_chunks}
    verified_citations: list[Citation] = []
    seen_ids: set[str] = set()

    for cid in cited_chunk_ids:
        clean_id = cid.strip()
        if clean_id in retrieved_map and clean_id not in seen_ids:
            chunk = retrieved_map[clean_id]
            verified_citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    filename=chunk.filename,
                    page_or_section=chunk.page_or_section,
                    chunk_position=chunk.chunk_position,
                )
            )
            seen_ids.add(clean_id)

    return sanitized.strip(), verified_citations
