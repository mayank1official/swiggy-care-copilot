import os
import re
import json
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sentence_transformers import SentenceTransformer

POLICY_PATH = "data/raw/policies.md"
CHUNKS_JSON = "data/processed/policy_chunks.json"
EMBS_NPY = "data/processed/policy_embeddings.npy"

_EMBEDDER = None

def get_embedder():
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = SentenceTransformer("all-MiniLM-L6-v2")
    return _EMBEDDER

def chunk_by_section(text):
    parts = re.split(r"(?=^## P\d+)", text, flags=re.MULTILINE)
    chunks = []
    for p in parts:
        p = p.strip()
        m = re.match(r"^## (P\d+)", p)
        if m:
            chunks.append({"id": m.group(1), "text": p})
    return chunks

def chunk_fixed_size(text, size=200):
    chunks = []
    for i in range(0, len(text), size):
        piece = text[i:i + size]
        chunks.append({"id": f"F{i // size + 1:02d}", "text": piece, "start": i, "end": i + len(piece)})
    return chunks

def cosine_sim(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)

def build_and_save_store():
    with open(POLICY_PATH, "r", encoding="utf-8") as f:
        text = f.read()
    chunks = chunk_by_section(text)
    embedder = get_embedder()
    embs = embedder.encode([c["text"] for c in chunks], show_progress_bar=False)
    assert embs.shape[1] == 384, f"Expected 384 dims, got {embs.shape[1]}"

    os.makedirs("data/processed", exist_ok=True)
    with open(CHUNKS_JSON, "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    np.save(EMBS_NPY, embs)
    return chunks, embs

def load_store():
    if not (os.path.exists(CHUNKS_JSON) and os.path.exists(EMBS_NPY)):
        return build_and_save_store()
    with open(CHUNKS_JSON, "r", encoding="utf-8") as f:
        chunks = json.load(f)
    embs = np.load(EMBS_NPY)
    return chunks, embs

def retrieve(query, k=3, store=None):
    if store is None:
        chunks, embs = load_store()
    else:
        chunks, embs = store
    embedder = get_embedder()
    q_emb = embedder.encode([query], show_progress_bar=False)[0]
    scored = []
    for c, e in zip(chunks, embs):
        score = cosine_sim(q_emb, e)
        scored.append({"id": c["id"], "text": c["text"], "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]

def keyword_retrieve(query, chunks, k=3):
    q_words = [w for w in re.sub(r"[^a-z\s]", " ", query.lower()).split() if w not in ENGLISH_STOP_WORDS]
    scored = []
    for c in chunks:
        c_words = set(re.sub(r"[^a-z\s]", " ", c["text"].lower()).split())
        overlap = sum(1 for w in q_words if w in c_words)
        scored.append({"id": c["id"], "text": c["text"], "score": float(overlap)})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:k]

if __name__ == "__main__":
    chunks, embs = build_and_save_store()
    print(f"Section store saved: {len(chunks)} chunks, embedding shape {embs.shape}")
