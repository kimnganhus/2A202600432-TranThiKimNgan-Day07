from typing import Callable
from .store import EmbeddingStore


class KnowledgeBaseAgent:
    def __init__(self, store, llm_fn):
        self.store = store
        self.llm_fn = llm_fn

    def answer(self, question: str, top_k: int = 3) -> str:
        results = self.store.search(question, top_k=top_k)

        context = "\n".join([r["content"] for r in results])

        prompt = f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

        return self.llm_fn(prompt)
