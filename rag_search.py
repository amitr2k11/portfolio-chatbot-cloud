import faiss
import pickle
import numpy as np

from pathlib import Path
from fastembed import TextEmbedding

BASE_DIR = Path(__file__).resolve().parent

index = faiss.read_index(
    str(BASE_DIR / "knowledge.index")
)

with open(BASE_DIR / "knowledge_chunks.pkl", "rb") as file:
    chunks = pickle.load(file)

model = TextEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    threads=1
)

def retrieve_context(question: str, top_k: int = 5) -> str:

    query_embedding = np.array(
    list(model.embed([question])),
    dtype=np.float32
)

    faiss.normalize_L2(query_embedding)

    scores, indices = index.search(
        query_embedding,
        min(15, len(chunks))
    )

    ranked = {}

    for score, idx in zip(scores[0], indices[0]):
        if idx >= 0:
            ranked[idx] = float(score)

    q = question.lower()

    # Identify company mentioned in question
    companies = ["acoustic", "solera", "rwazi", "loconav"]

    target_company = next(
        (company for company in companies if company in q),
        None
    )

    # Add company-specific relevance
    if target_company:
        for idx, chunk in enumerate(chunks):
            content = chunk.lower()

            if target_company in content:
                ranked[idx] = ranked.get(idx, 0) + 0.30

    # Add responsibility-specific relevance
    terms = [
        "product backlog",
        "sprint prioritisation",
        "impact-based scoring",
        "route optimisation",
        "ev fleet",
        "acceptance criteria",
        "user stories"
    ]

    for idx, chunk in enumerate(chunks):
        content = chunk.lower()

        for term in terms:
            if term in q and term in content:
                ranked[idx] = ranked.get(idx, 0) + 0.20

    
    selected = sorted(
        ranked.items(),
        key=lambda item: item[1],
        reverse=True
    )

    selected_indices = []

    # Keep the highest-ranked chunks
    for idx, score in selected:
        if idx not in selected_indices:
            selected_indices.append(idx)

        if len(selected_indices) >= top_k:
            break

    # Include the next chunk when a company heading
    # and its responsibilities are split across chunks.
    if target_company:
        for idx, chunk in enumerate(chunks):
            content = chunk.lower()

            if target_company in content:
                if idx + 1 < len(chunks):
                    next_chunk = chunks[idx + 1].lower()

                    if any(term in next_chunk for term in [
                        "product responsibilities:",
                        "key responsibilities:",
                        "responsibilities:"
                    ]):
                        if idx + 1 not in selected_indices:
                            selected_indices.append(idx + 1)

    return "\n\n".join(
        chunks[idx] for idx in selected_indices
    )
