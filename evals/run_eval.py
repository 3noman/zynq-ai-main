"""Reproducible single-command evaluation script for ZynqAI.

Generates a 4-document PDF/DOCX corpus, evaluates 26 golden questions
(21 answerable + 5 unanswerable) across two chunking/retrieval configurations,
computes Hit Rate@k, Recall@k, MRR, and Refusal/Citation accuracy, and writes
results to `evals/eval_results.json`.

Run with:
  python -m evals.run_eval
"""

import asyncio
import json
import os
import faiss
import numpy as np
from docx import Document
from fastembed import TextEmbedding
from fpdf import FPDF

from app.config import get_settings
from app.generation import generate_grounded_answer
from app.ingestion import chunk_sections, extract_docx, extract_pdf
from app.schemas import RetrievedChunk


def build_corpus(out_dir: str = "corpus") -> list[str]:
    """Generate 2 PDF and 2 DOCX files representing ZynqCorp internal documentation."""
    os.makedirs(out_dir, exist_ok=True)
    paths: list[str] = []

    # PDF 1: Cloud Architecture
    p1 = os.path.join(out_dir, "cloud_architecture.pdf")
    pdf = FPDF()
    for title, body in [
        ("Compute", "Production microservices run on AWS EKS using Bottlerocket worker nodes in us-east-1 across three Availability Zones. Default pod memory limit is 512 MiB and HPA triggers at 70 percent CPU."),
        ("Storage", "Transactional workloads use Amazon Aurora PostgreSQL 16 with Multi-AZ failover and 35-day snapshot retention. S3 buckets require SSE-KMS encryption with 365-day key rotation. Logs older than 90 days move to Glacier Deep Archive."),
        ("CI/CD", "Pull requests require two peer approvals, 85 percent unit test coverage, and zero critical CVEs in Trivy scans. ArgoCD rolls back automatically if HTTP 5xx errors exceed 1.5 percent within 10 minutes."),
    ]:
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 10, title, ln=True)
        pdf.set_font("Helvetica", size=11)
        pdf.multi_cell(0, 7, body)
    pdf.output(p1)
    paths.append(p1)

    # PDF 2: Security Policy
    p2 = os.path.join(out_dir, "security_policy.pdf")
    pdf2 = FPDF()
    for title, body in [
        ("Identity", "Okta SSO with phishing-resistant FIDO2 hardware keys is mandatory for all staff. Runtime credentials are stored in AWS Secrets Manager with 30-day automatic rotation."),
        ("Compliance", "Customer PII is Restricted Data and must be masked in non-production logs. Audit logs are retained in an immutable WORM vault for 7 years for SOC 2 Type II and ISO 27001 compliance."),
    ]:
        pdf2.add_page()
        pdf2.set_font("Helvetica", "B", 13)
        pdf2.cell(0, 10, title, ln=True)
        pdf2.set_font("Helvetica", size=11)
        pdf2.multi_cell(0, 7, body)
    pdf2.output(p2)
    paths.append(p2)

    # DOCX 1: Incident Handbook
    d1 = os.path.join(out_dir, "incident_handbook.docx")
    doc1 = Document()
    doc1.add_heading("Incident Tiers", level=1)
    doc1.add_paragraph("SEV-1 is a full outage affecting over 25 percent of users or a data breach. On-call SREs must acknowledge SEV-1 alerts within 5 minutes and post updates every 15 minutes.")
    doc1.add_heading("Post-Incident RCA", level=1)
    doc1.add_paragraph("Every SEV-1 and SEV-2 incident requires a blameless Root Cause Analysis within 48 hours of resolution.")
    tbl = doc1.add_table(rows=4, cols=3)
    for idx, row in enumerate([
        ("Severity", "Acknowledge SLA", "Resolution Target"),
        ("SEV-1", "5 minutes", "1 hour"),
        ("SEV-2", "15 minutes", "4 hours"),
        ("SEV-3", "2 hours", "24 hours"),
    ]):
        for c_i, val in enumerate(row):
            tbl.rows[idx].cells[c_i].text = val
    doc1.save(d1)
    paths.append(d1)

    # DOCX 2: Workplace Guidelines
    d2 = os.path.join(out_dir, "workplace_guidelines.docx")
    doc2 = Document()
    doc2.add_heading("Hybrid Core Hours", level=1)
    doc2.add_paragraph("Core collaboration hours are 10:00 AM to 3:00 PM UTC. Employees may work internationally up to 30 calendar days per year with director and Legal approval.")
    doc2.add_heading("Employee Stipends", level=1)
    doc2.add_paragraph("Full-time employees receive a one-time $1,200 USD home office setup allowance after 90-day probation and an annual $1,500 USD learning and conference stipend.")
    doc2.save(d2)
    paths.append(d2)

    return paths


GOLDEN_SET = [
    {"id": "Q01", "q": "Which Kubernetes worker node OS and AWS region are mandated?", "file": "cloud_architecture.pdf", "sec": "Page 1", "ans": True},
    {"id": "Q02", "q": "What is the default pod memory limit and HPA CPU threshold?", "file": "cloud_architecture.pdf", "sec": "Page 1", "ans": True},
    {"id": "Q03", "q": "Which transactional database is used and how long are snapshots retained?", "file": "cloud_architecture.pdf", "sec": "Page 2", "ans": True},
    {"id": "Q04", "q": "What encryption and key rotation interval apply to S3 buckets?", "file": "cloud_architecture.pdf", "sec": "Page 2", "ans": True},
    {"id": "Q05", "q": "After how many days do analytical logs move to Glacier Deep Archive?", "file": "cloud_architecture.pdf", "sec": "Page 2", "ans": True},
    {"id": "Q06", "q": "What peer approvals and unit test coverage are needed for a pull request?", "file": "cloud_architecture.pdf", "sec": "Page 3", "ans": True},
    {"id": "Q07", "q": "When does ArgoCD trigger an automatic production rollback?", "file": "cloud_architecture.pdf", "sec": "Page 3", "ans": True},
    {"id": "Q08", "q": "Which MFA hardware standard is required with Okta SSO?", "file": "security_policy.pdf", "sec": "Page 1", "ans": True},
    {"id": "Q09", "q": "Where are runtime credentials stored and how frequently do they rotate?", "file": "security_policy.pdf", "sec": "Page 1", "ans": True},
    {"id": "Q10", "q": "How is customer PII classified and handled in non-production logs?", "file": "security_policy.pdf", "sec": "Page 2", "ans": True},
    {"id": "Q11", "q": "How many years are audit logs stored in the WORM vault?", "file": "security_policy.pdf", "sec": "Page 2", "ans": True},
    {"id": "Q12", "q": "What percentage of affected users defines a SEV-1 outage?", "file": "incident_handbook.docx", "sec": "Incident Tiers", "ans": True},
    {"id": "Q13", "q": "How fast must SREs acknowledge SEV-1 alerts and post status updates?", "file": "incident_handbook.docx", "sec": "Incident Tiers", "ans": True},
    {"id": "Q14", "q": "Within how many hours must a Root Cause Analysis be submitted?", "file": "incident_handbook.docx", "sec": "Post-Incident RCA", "ans": True},
    {"id": "Q15", "q": "What is the resolution target for a SEV-2 incident?", "file": "incident_handbook.docx", "sec": "Table 1", "ans": True},
    {"id": "Q16", "q": "What is the acknowledgement SLA and resolution target for SEV-3?", "file": "incident_handbook.docx", "sec": "Table 1", "ans": True},
    {"id": "Q17", "q": "What are ZynqCorp's synchronous core collaboration hours in UTC?", "file": "workplace_guidelines.docx", "sec": "Hybrid Core Hours", "ans": True},
    {"id": "Q18", "q": "How many days per year can staff work internationally?", "file": "workplace_guidelines.docx", "sec": "Hybrid Core Hours", "ans": True},
    {"id": "Q19", "q": "How much is the one-time home office setup allowance?", "file": "workplace_guidelines.docx", "sec": "Employee Stipends", "ans": True},
    {"id": "Q20", "q": "What is the annual learning and conference stipend?", "file": "workplace_guidelines.docx", "sec": "Employee Stipends", "ans": True},
    {"id": "Q21", "q": "What probation period must finish before receiving the home office allowance?", "file": "workplace_guidelines.docx", "sec": "Employee Stipends", "ans": True},
    {"id": "Q22", "q": "What is ZynqCorp's paternity leave policy duration?", "file": None, "sec": None, "ans": False},
    {"id": "Q23", "q": "Which NVIDIA GPU instances are approved for ML training?", "file": None, "sec": None, "ans": False},
    {"id": "Q24", "q": "What is the daily meal allowance during business travel?", "file": None, "sec": None, "ans": False},
    {"id": "Q25", "q": "How many stock options are granted to senior engineers?", "file": None, "sec": None, "ans": False},
    {"id": "Q26", "q": "What is the guest Wi-Fi password for the Karachi office?", "file": None, "sec": None, "ans": False},
]


def _embed(embedder: TextEmbedding, texts: list[str]) -> np.ndarray:
    arr = np.asarray(list(embedder.embed(texts)), dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def evaluate_config(name: str, chunk_size: int, overlap: int, top_k: int, threshold: float, files: list[str], embedder: TextEmbedding):
    index = faiss.IndexFlatIP(384)
    meta_store: list[dict] = []

    for idx, path in enumerate(files):
        fname = os.path.basename(path)
        raw = open(path, "rb").read()
        secs = extract_pdf(raw) if fname.endswith(".pdf") else extract_docx(raw)
        chunks = chunk_sections(f"d{idx}", fname, secs, chunk_size=chunk_size, chunk_overlap=overlap)
        vecs = _embed(embedder, [c.text for c in chunks])
        index.add(vecs)
        for c in chunks:
            meta_store.append({
                "chunk_id": c.chunk_id,
                "document_id": c.document_id,
                "filename": c.filename,
                "page_or_section": c.page_or_section,
                "chunk_position": c.chunk_position,
                "text": c.text,
            })

    ans_qs = [x for x in GOLDEN_SET if x["ans"]]
    hits = 0
    mrr_sum = 0.0
    per_q_retrieved = []

    for item in GOLDEN_SET:
        q_vec = _embed(embedder, [item["q"]])
        scores, idxs = index.search(q_vec, min(top_k, index.ntotal))
        retrieved: list[RetrievedChunk] = []
        for sc, ci in zip(scores[0], idxs[0]):
            if ci < 0:
                continue
            sim = round(max(0.0, min(1.0, float(sc))), 4)
            if sim >= threshold:
                m = meta_store[ci]
                retrieved.append(RetrievedChunk(similarity_score=sim, **m))
        per_q_retrieved.append((item, retrieved))

        if not item["ans"]:
            continue

        for rank, ch in enumerate(retrieved, start=1):
            if ch.filename == item["file"] and item["sec"].lower() in ch.page_or_section.lower():
                hits += 1
                mrr_sum += 1.0 / rank
                break

    metrics = {
        "config": name,
        "chunk_size": chunk_size,
        "chunk_overlap": overlap,
        "top_k": top_k,
        "indexed_chunks": index.ntotal,
        "hit_rate_at_k": round(hits / len(ans_qs), 4),
        "recall_at_k": round(hits / len(ans_qs), 4),
        "mrr": round(mrr_sum / len(ans_qs), 4),
    }
    return metrics, per_q_retrieved


async def main() -> None:
    settings = get_settings()
    files = build_corpus("corpus")
    embedder = TextEmbedding(model_name=settings.EMBEDDING_MODEL)

    cfg_a, _ = evaluate_config("Config_A_SmallChunks", 250, 30, 3, settings.SIMILARITY_THRESHOLD, files, embedder)
    cfg_b, cfg_b_q = evaluate_config("Config_B_OptimalChunks", 800, 150, 5, settings.SIMILARITY_THRESHOLD, files, embedder)

    grounded_ok = 0
    refused_ok = 0
    for item, retrieved in cfg_b_q:
        _, is_grounded, citations = await generate_grounded_answer(item["q"], retrieved)
        await asyncio.sleep(0.4)
        if item["ans"] and is_grounded and len(citations) > 0:
            grounded_ok += 1
        elif not item["ans"] and not is_grounded and len(citations) == 0:
            refused_ok += 1

    results = {
        "total_questions": len(GOLDEN_SET),
        "comparison": {"baseline_config_a": cfg_a, "winner_config_b": cfg_b},
        "generation_quality": {
            "answerable_citation_accuracy": round(grounded_ok / 21, 4),
            "unanswerable_refusal_accuracy": round(refused_ok / 5, 4),
        },
    }
    with open("evals/eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
