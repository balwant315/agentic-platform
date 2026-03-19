import os
import requests
from app.vector_db import search_similar

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
EMBEDDING_URL = "https://openrouter.ai/api/v1/embeddings"
EMBEDDING_MODEL = "openai/text-embedding-3-small"


# -----------------------------
# CHUNKING
# -----------------------------
def chunk_text(text: str, chunk_size: int = 100):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


# -----------------------------
# SINGLE EMBEDDING
# -----------------------------
def embed_text(text: str):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text
    }

    response = requests.post(
        EMBEDDING_URL,
        json=payload,
        headers=headers,
        timeout=60
    )

    if response.status_code != 200:
        raise Exception(f"Embedding error: {response.text}")

    return response.json()["data"][0]["embedding"]


# -----------------------------
# BATCH EMBEDDING
# -----------------------------
def embed_batch(text_list):
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
    }

    payload = {
        "model": EMBEDDING_MODEL,
        "input": text_list
    }

    response = requests.post(
        EMBEDDING_URL,
        json=payload,
        headers=headers,
        timeout=120
    )

    if response.status_code != 200:
        raise Exception(f"Batch embedding error: {response.text}")

    data = response.json()["data"]
    return [item["embedding"] for item in data]


# -----------------------------
# RETRIEVAL
# Accepts a precomputed embedding to avoid redundant API calls.
# -----------------------------
def semantic_retrieve(query_embedding: list, top_k: int = 3, tenant_id: str | None = None):
    rows = search_similar(query_embedding, top_k, tenant_id=tenant_id)

    print("\n===== SIMILARITY DEBUG =====")
    for r in rows:
        print("Chunk ID:", r[0])
        print("Parent Doc:", r[1])
        print("Distance:", r[3])
        print("Preview:", r[2][:150])
        print("-" * 50)
    print("===== END DEBUG =====\n")

    return [
        {
            "chunk_id": r[0],
            "parent_doc_id": r[1],
            "content": r[2],
            "distance": r[3]
        }
        for r in rows
    ]