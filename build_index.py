
from pathlib import Path
import pickle

import faiss
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load knowledge base
knowledge_path = Path("knowledge.txt")
text = knowledge_path.read_text(encoding="utf-8")

if not text.strip():
    raise ValueError("knowledge.txt is empty")

# 2. Split into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,
    chunk_overlap=100
)
chunks = splitter.split_text(text)

print(f"Total chunks created: {len(chunks)}")

# 3. Generate embeddings
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
embeddings = model.encode(
    chunks,
    convert_to_numpy=True,
    normalize_embeddings=True
)

# 4. Create FAISS index
index = faiss.IndexFlatIP(embeddings.shape[1])
index.add(embeddings)

# 5. Save index and chunks
faiss.write_index(index, "knowledge.index")

with open("knowledge_chunks.pkl", "wb") as file:
    pickle.dump(chunks, file)

print("SUCCESS: FAISS knowledge index created.")
