"""Validate the text retrieval index without network or ML dependencies."""
from rag_search import CHUNKS, retrieve_context

if __name__ == "__main__":
    assert retrieve_context("Who is Amit Ranjan?")
    print(f"Validated {len(CHUNKS)} knowledge chunks")
