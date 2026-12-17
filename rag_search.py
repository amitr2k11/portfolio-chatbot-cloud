"""Retrieve current portfolio knowledge with lazy semantic and lexical search.

The source file is authoritative. A small in-process cosine index is rebuilt
from that text on each service start (first relevant request), so old binary
artifacts cannot silently override new facts. No pickle deserialization.
"""
from pathlib import Path
from threading import Lock
import logging
import re

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COMPANIES = ("acoustic", "rwazi", "solera", "loconav")
STOPWORDS = set("a an and are as at be been by can could did do does for from had has have he how i in is it its me of on or our please she should tell that the their them they this to us was were what when where which who will with would you your amit ranjan s".split())
_RE = re.compile(r"[a-z0-9]+")
_model = None
_vectors = None
_lock = Lock()


def terms(value):
    return {w for w in _RE.findall(value.lower()) if w not in STOPWORDS}


def make_chunks(text):
    # Section headers retain context for ambiguous chunks. The employment
    # sections have explicit company headers, so targeted queries stay focused.
    section = "Overview"
    company = ""
    chunks = []
    buffer = []

    def flush():
        if not buffer:
            return
        label = " / ".join(x for x in (section, company) if x)
        body = "\n".join(buffer).strip()
        if body:
            chunks.append((company.lower(), f"[{label}]\n{body}"))
        buffer.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line or set(line) == {"="}:
            continue
        if re.match(r"^\d+\. [A-Z][A-Z &—-]+$", line):
            flush()
            section, company = line, ""
        elif line.lower() in COMPANIES:
            flush()
            company = line
        elif line.startswith("Q:"):
            flush()
            buffer.append(line)
        else:
            if buffer and sum(len(item) + 1 for item in buffer) + len(line) > 1050:
                flush()
            buffer.append(line)
    flush()
    return chunks


CHUNKS = make_chunks((BASE_DIR / "knowledge.txt").read_text(encoding="utf-8"))
if not CHUNKS:
    raise ValueError("Portfolio knowledge base is empty")


def _normalized(matrix):
    values = np.asarray(matrix, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def get_semantic_index():
    global _model, _vectors
    if _vectors is None:
        with _lock:
            if _vectors is None:
                from fastembed import TextEmbedding
                model = TextEmbedding(model_name=MODEL_NAME, threads=1)
                vectors = _normalized(list(model.embed([body for _, body in CHUNKS])))
                _model, _vectors = model, vectors
    return _model, _vectors


def _targets(question):
    q = question.lower()
    named = [company for company in COMPANIES if company in q]
    if named:
        return set(named)
    if re.search(r"\b(most recent|latest|last|current)\b.*\b(role|job|employer|company|position)\b", q):
        return {"acoustic"}
    return set()


def retrieve_context(question: str, top_k: int = 5) -> str:
    if not question.strip() or top_k < 1:
        return ""
    q = question.lower()
    query_terms = terms(question)
    targets = _targets(question)
    candidates = [
        i for i, (company, _) in enumerate(CHUNKS)
        if not targets or company in targets
    ]
    if not candidates:
        return ""

    semantic = None
    try:
        model, vectors = get_semantic_index()
        query_vector = _normalized(list(model.embed([question])))[0]
        semantic = vectors @ query_vector
    except Exception:
        logger.warning("Semantic retrieval unavailable; using keyword fallback")

    ranked = []
    for i in candidates:
        company, body = CHUNKS[i]
        lexical = len(query_terms & terms(body)) / max(len(query_terms), 1)
        semantic_score = float(semantic[i]) if semantic is not None else 0.0
        if not targets and lexical == 0 and (semantic is None or semantic_score < 0.33):
            continue
        score = 0.75 * semantic_score + 0.25 * lexical if semantic is not None else lexical
        if targets and company in targets:
            score += 0.10
        if re.search(r"\b(who is|about amit|tell me about)\b", q) and "IDENTITY AND PROFESSIONAL POSITIONING" in body:
            score += 0.40
        ranked.append((score, i))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    chosen = [CHUNKS[i][1] for _, i in ranked[:top_k]]
    return "\n\n".join(chosen)
