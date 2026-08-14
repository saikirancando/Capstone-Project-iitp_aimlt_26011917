"""Ingestion + retrieval: chunk the Zepto policy docs, embed them locally
with sentence-transformers (all-MiniLM-L6-v2), and store/query them in a
ChromaDB collection using cosine similarity. No API key, no network call
to any LLM provider - this stage always runs "for real" regardless of
MOCK_LLM, since local embedding needs neither.
"""
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
PERSIST_DIR = BASE_DIR / "chroma_store"
COLLECTION_NAME = "zepto_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_client = None


def get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(PERSIST_DIR))
    return _client


def load_documents():
    """One chunk per document - each policy doc is a single short paragraph,
    so per-document chunking (as explicitly allowed by the task) is enough."""
    docs = []
    for path in sorted(DOCS_DIR.glob("doc_*.txt")):
        docs.append({
            "id": path.stem,          # "doc_01"
            "text": path.read_text().strip(),
            "source": path.name,      # "doc_01.txt"
        })
    return docs


def build_collection(force_rebuild=False):
    """Idempotent: creates the collection and embeds the corpus into it only
    if it isn't already populated (or if force_rebuild=True)."""
    client = get_client()
    if force_rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )

    if collection.count() == 0:
        docs = load_documents()
        model = get_model()
        embeddings = model.encode([d["text"] for d in docs]).tolist()
        collection.add(
            ids=[d["id"] for d in docs],
            documents=[d["text"] for d in docs],
            embeddings=embeddings,
            metadatas=[{"source": d["source"]} for d in docs],
        )
    return collection


def retrieve_top_k(query: str, k: int = 3):
    """Embed the query and return the top-k most similar chunks (cosine
    similarity, via the collection's hnsw:space=cosine config)."""
    collection = build_collection()
    model = get_model()
    query_embedding = model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=k)

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append({
            "id": results["ids"][0][i],
            "document": results["documents"][0][i],
            "distance": results["distances"][0][i],
        })
    return chunks


if __name__ == "__main__":
    collection = build_collection(force_rebuild=True)
    print(f"Collection '{COLLECTION_NAME}' now has {collection.count()} chunks.")
    for r in retrieve_top_k("Is delivery free?", k=3):
        print(r["id"], round(r["distance"], 4), r["document"][:80])
