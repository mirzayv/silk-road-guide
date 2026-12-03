"""RAG over the landmark knowledge base.

Chunks: one per '## ' section of knowledge/*.md, with the landmark name prepended.
Embeddings: intfloat/multilingual-e5-small (works for UZ/RU/EN/KO questions over English text).
Vector store: Qdrant in local (embedded) mode, cosine distance.
Generation: Gemini (GEMINI_API_KEY env var); without a key the API returns the retrieved passages only.
"""
import glob
import os
import re

import requests
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB_DIR = os.path.join(ROOT, "knowledge")
COLLECTION = "landmarks"
EMBED_MODEL = "intfloat/multilingual-e5-small"
# tried in order; on 429/503 (quota or overload) the next model is used
GEMINI_MODELS = os.environ.get("GEMINI_MODELS", "gemini-flash-latest,gemini-3.5-flash-lite,gemini-flash-lite-latest").split(",")
LANG_NAMES = {"uz": "Uzbek (Latin script)", "ru": "Russian", "en": "English", "ko": "Korean"}

_embedder = None
_client = None


def embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(EMBED_MODEL)
    return _embedder


def load_chunks():
    chunks = []
    for path in sorted(glob.glob(os.path.join(KB_DIR, "*.md"))):
        text = open(path, encoding="utf-8").read()
        meta = dict(re.findall(r"^(\w+): (.+)$", text.split("---")[1], re.M))
        for section in re.split(r"^## ", text.split("---", 2)[2], flags=re.M)[1:]:
            title, _, body = section.partition("\n")
            chunks.append({
                "landmark": meta["id"], "name": meta["name"], "city": meta["city"],
                "section": title.strip(), "text": body.strip(), "source": meta["source"].split(" ; ")[0],
            })
    return chunks


def build_index():
    global _client
    chunks = load_chunks()
    # e5 expects "passage: " for documents and "query: " for questions
    docs = [f"passage: {c['name']} ({c['city']}) — {c['section']}. {c['text']}" for c in chunks]
    vecs = embedder().encode(docs, normalize_embeddings=True)
    _client = QdrantClient(":memory:")
    _client.create_collection(COLLECTION, vectors_config=VectorParams(size=len(vecs[0]), distance=Distance.COSINE))
    _client.upsert(COLLECTION, [PointStruct(id=i, vector=v.tolist(), payload=c) for i, (v, c) in enumerate(zip(vecs, chunks))])
    return len(chunks)


def retrieve(question, landmark=None, k=4):
    if _client is None:
        build_index()
    qv = embedder().encode(f"query: {question}", normalize_embeddings=True).tolist()
    flt = Filter(must=[FieldCondition(key="landmark", match=MatchValue(value=landmark))]) if landmark else None
    hits = _client.query_points(COLLECTION, query=qv, query_filter=flt, limit=k).points
    return [{**h.payload, "score": round(h.score, 3)} for h in hits]


def generate(question, passages, lang):
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    context = "\n\n".join(f"[{i + 1}] {p['name']} — {p['section']}: {p['text']}" for i, p in enumerate(passages))
    prompt = (
        "You are a tour guide for historic sites in Uzbekistan. Answer the visitor's question using ONLY the "
        "numbered passages below. Cite the passages you used like [1]. If the passages do not contain the answer, "
        "say you don't have that information and suggest asking at the ticket office or a local guide. "
        f"Answer in {LANG_NAMES.get(lang, 'English')}, in 2-4 sentences, without a greeting.\n\n"
        f"Passages:\n{context}\n\nQuestion: {question}"
    )
    last_error = None
    for model in GEMINI_MODELS:
        try:
            r = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model.strip()}:generateContent",
                headers={"x-goog-api-key": key}, timeout=20,
                json={"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"temperature": 0.2}},
            )
        except requests.Timeout as e:
            last_error = e
            continue
        if r.status_code in (429, 503):
            last_error = requests.HTTPError(f"{model}: {r.status_code}")
            continue
        r.raise_for_status()
        parts = r.json()["candidates"][0]["content"]["parts"]
        return "".join(p["text"] for p in parts if "text" in p and not p.get("thought")).strip()
    raise last_error


def ask(question, landmark=None, lang="en"):
    passages = retrieve(question, landmark)
    answer = generate(question, passages, lang)
    return {
        "answer": answer,
        "mode": "generated" if answer else "retrieval-only (set GEMINI_API_KEY to enable answers)",
        "sources": [{"n": i + 1, "landmark": p["name"], "section": p["section"], "score": p["score"],
                     "text": p["text"], "url": p["source"]} for i, p in enumerate(passages)],
    }
