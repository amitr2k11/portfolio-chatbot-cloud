"""Optional local retrieval warm-up; production builds on demand from knowledge.txt."""
from rag_search import CHUNKS, get_semantic_index

if __name__ == "__main__":
    _, vectors = get_semantic_index()
    print(f"Validated {len(CHUNKS)} knowledge chunks; vector shape: {vectors.shape}")
