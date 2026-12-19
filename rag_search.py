"""Memory-light lexical RAG over authoritative portfolio knowledge. No model downloads, pickle or ML runtime."""
from pathlib import Path
import logging
import re

import math
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)
COMPANIES = ("acoustic", "rwazi", "solera", "loconav", "kloudone")
STOPWORDS = set("a an and are as at be been by can could did do does for from had has have he how i in is it its me of on or our please she should tell that the their them they this to us was were what when where which who will with would you your amit ranjan s".split())
_RE = re.compile(r"[a-z0-9]+")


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
            if line.startswith("8. STRICT ANSWERING RULES"):
                break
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



# The corpus is small; rank relevant passages with inverse-document frequency.
TOKENS = [terms(body) for _, body in CHUNKS]
DF = Counter(word for words in TOKENS for word in words)
FAQ = {}
for _, body in CHUNKS:
    lines = body.splitlines()
    if len(lines) >= 3 and lines[1].startswith("Q: ") and lines[2].startswith("A: "):
        FAQ[lines[1][3:].strip()] = lines[2][3:].strip()

def canonical(q):
    return " ".join(_RE.findall(q.lower().replace("’", "'")))

ALIASES = {
    "who is amit": "Who is Amit Ranjan?",
    "tell me about amit": "Who is Amit Ranjan?",
    "what product management experience does amit have": "Is Amit a Product Manager or a Data Analyst?",
    "what product and ai projects has amit built": "What projects has Amit built?",
    "what are amit s ai and ml projects": "What projects has Amit built?",
    "what was amit s most recent role": "Is Amit available to join? What is his notice period or earliest joining date?",
}

def faq_answer(question):
    key = canonical(question)
    for q, answer in FAQ.items():
        if canonical(q) == key or q == ALIASES.get(key):
            return answer
    return ""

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
    query = terms(question)
    targets = _targets(question)
    faq = faq_answer(question)
    identity = canonical(question) in ("who is amit", "who is amit ranjan", "tell me about amit", "tell me about amit ranjan")
    ranked = []
    for i, (company, body) in enumerate(CHUNKS):
        if targets and company not in targets:
            continue
        overlap = query & TOKENS[i]
        score = sum(math.log(1 + len(CHUNKS) / DF[w]) for w in overlap)
        if targets:
            score += 0.5
        if identity and "IDENTITY AND PROFESSIONAL POSITIONING" in body:
            score += 10
        if "project" in q and ("PORTFOLIO PROJECTS" in body or "ADDITIONAL PORTFOLIO PROJECT" in body):
            score += 3
        if score > 0:
            ranked.append((score, i))
    ranked.sort(key=lambda row: (-row[0], row[1]))
    chosen = [CHUNKS[i][1] for _, i in ranked[:top_k]]
    if faq:
        chosen.insert(0, "Verified FAQ response: " + faq)
    return "\n\n".join(chosen)
