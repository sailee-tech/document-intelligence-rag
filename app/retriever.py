"""Hybrid retrieval: FAISS (meaning) + BM25 (keywords) -> RRF -> cross-encoder."""
import re
import threading

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from .config import Settings

STOPWORDS = set("a an the is are was were of to in on for and or what how do does "
                "i my we can be it this that with when who which much many".split())


def tokenize(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Merge ranked lists using positions only, so score scales do not matter."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class HybridRetriever:
    def __init__(self, embeddings, reranker, settings: Settings):
        self.embeddings, self.reranker, self.settings = embeddings, reranker, settings
        self.chunks: list[Document] = []
        self.vectors: list[list[float]] = []
        self.faiss = self.bm25 = None
        self.lock = threading.RLock()

    def add(self, chunks: list[Document]) -> None:
        """Add a document. Re-uploading the same file name replaces it."""
        vectors = self.embeddings.embed_documents([c.page_content for c in chunks])
        with self.lock:
            self.remove(chunks[0].metadata["source"])
            self.chunks += chunks
            self.vectors += vectors
            self._rebuild()

    def remove(self, source: str) -> bool:
        with self.lock:
            keep = [i for i, c in enumerate(self.chunks) if c.metadata["source"] != source]
            if len(keep) == len(self.chunks):
                return False
            self.chunks = [self.chunks[i] for i in keep]
            self.vectors = [self.vectors[i] for i in keep]
            self._rebuild()
            return True

    def sources(self) -> list[str]:
        return sorted({c.metadata["source"] for c in self.chunks})

    def _rebuild(self) -> None:
        if not self.chunks:
            self.faiss = self.bm25 = None
            return
        texts = [c.page_content for c in self.chunks]
        self.faiss = FAISS.from_embeddings(
            list(zip(texts, self.vectors)), self.embeddings,
            metadatas=[{"i": i} for i in range(len(texts))])
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])

    def dense(self, query: str) -> list[int]:
        hits = self.faiss.similarity_search(query, k=self.settings.candidates)
        return [d.metadata["i"] for d in hits]

    def sparse(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [i for i in order if scores[i] != 0][: self.settings.candidates]

    def retrieve(self, queries: list[str], mode: str = "full") -> list[tuple[Document, float]]:
        """queries[0] is the user's question. mode: dense | bm25 | hybrid | full."""
        with self.lock:
            if not self.chunks:
                return []
            rankings = []
            for q in queries:
                if mode != "bm25":
                    rankings.append(self.dense(q))
                if mode != "dense":
                    rankings.append(self.sparse(q))
            fused = reciprocal_rank_fusion(rankings, self.settings.rrf_k)

            # Small chunks find the spot; return the larger parent section once.
            parents: dict[str, Document] = {}
            for i in fused[: self.settings.candidates]:
                meta = self.chunks[i].metadata
                parents.setdefault(meta["parent_id"], Document(
                    page_content=meta["parent"], metadata=meta))
            docs = list(parents.values())

        if mode != "full" or not docs:
            return [(d, 1.0) for d in docs[: self.settings.top_k]]
        scores = self.reranker.score(queries[0], [d.page_content for d in docs])
        ranked = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)
        return ranked[: self.settings.top_k]
