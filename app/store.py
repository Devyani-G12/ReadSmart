import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer
from . import config


class VectorStore:
    def __init__(self):
        self.model = SentenceTransformer(config.EMBED_MODEL)
        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        self.col = client.get_or_create_collection("papers", metadata={"hnsw:space": "cosine"})

    def embed(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))

    def add(self, chunks):
        if not chunks:
            return
        texts = [c["text"] for c in chunks]
        self.col.upsert(
            ids=[c["id"] for c in chunks],
            documents=texts,
            embeddings=self.embed(texts).tolist(),
            metadatas=[{"doc": c["doc"], "page": c["page"]} for c in chunks],
        )

    def search(self, query, k=config.TOP_K):
        if self.col.count() == 0:
            return []
        res = self.col.query(query_embeddings=self.embed([query]).tolist(), n_results=k)
        hits = []
        for i in range(len(res["ids"][0])):
            meta = res["metadatas"][0][i]
            hits.append({
                "id": res["ids"][0][i],
                "doc": meta["doc"],
                "page": meta["page"],
                "text": res["documents"][0][i],
                "score": 1 - res["distances"][0][i],
            })
        return hits

    def documents(self):
        metas = self.col.get(include=["metadatas"])["metadatas"]
        counts = {}
        for m in metas:
            counts[m["doc"]] = counts.get(m["doc"], 0) + 1
        return counts

    def remove(self, doc):
        self.col.delete(where={"doc": doc})
