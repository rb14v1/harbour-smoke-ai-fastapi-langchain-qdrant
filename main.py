import os

from fastapi import FastAPI
from fastapi.responses import JSONResponse, PlainTextResponse
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from embed import chat, embeddings

app = FastAPI()


@app.get("/healthz", response_class=PlainTextResponse)
def healthz():
    return "ok"


@app.get("/smoke")
def smoke():
    url = os.environ.get("QDRANT_URL")
    if not url:
        return JSONResponse({"ok": False, "error": "QDRANT_URL is not set"}, status_code=500)
    text = "harbour smoke test"
    try:
        emb, embedder = embeddings()
        dims = len(emb.embed_query(text))
        name = f"smoke_lc_{embedder}"  # one collection per embedder: the vector sizes differ
        client = QdrantClient(url=url)
        if not client.collection_exists(name):
            client.create_collection(name, vectors_config=VectorParams(size=dims, distance=Distance.COSINE))
        store = QdrantVectorStore(client=client, collection_name=name, embedding=emb)
        store.add_texts([text])
        hit = store.similarity_search(text, k=1)[0].page_content
        answer = chat("Reply with one word: ok")
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=500)
    return {"ok": hit == text, "store": "qdrant", "embedder": embedder, "chat": answer, "dims": dims, "nearest": hit}
