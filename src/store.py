from __future__ import annotations
from typing import Any, Callable

from .embeddings import _mock_embed
from .models import Document


def compute_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class EmbeddingStore:
    def __init__(self, collection_name="default", embedding_fn=None):
        from .embeddings import _mock_embed

        self.collection_name = collection_name
        self.embedding_fn = embedding_fn or _mock_embed
        self._store = []

    def _make_record(self, doc):
        return {
            "id": doc.id,
            "content": doc.content,
            "embedding": self.embedding_fn(doc.content),
            "metadata": doc.metadata or {}
        }

    def add_documents(self, docs):
        for doc in docs:
            self._store.append(self._make_record(doc))

    def _search_records(self, query, records, top_k):
        query_emb = self.embedding_fn(query)

        results = []
        for r in records:
            score = compute_similarity(query_emb, r["embedding"])
            results.append({
                "content": r["content"],
                "metadata": r["metadata"],
                "score": score
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def search(self, query, top_k=5):
        return self._search_records(query, self._store, top_k)

    def get_collection_size(self):
        return len(self._store)

    def search_with_filter(self, query, top_k=3, metadata_filter=None):
        if metadata_filter:
            filtered = [
                r for r in self._store
                if all(r["metadata"].get(k) == v for k, v in metadata_filter.items())
            ]
        else:
            filtered = self._store

        return self._search_records(query, filtered, top_k)

    def delete_document(self, doc_id):
        before = len(self._store)

        self._store = [
            r for r in self._store
            if r["id"] != doc_id
        ]

        return len(self._store) < before