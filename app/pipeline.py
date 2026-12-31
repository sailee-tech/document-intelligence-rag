"""The RAG flow: rewrite -> retrieve -> gate -> generate -> verify citations."""
import logging
import re

from .config import Settings
from .generator import NOT_FOUND

log = logging.getLogger(__name__)


class RAGPipeline:
    def __init__(self, retriever, llm, settings: Settings):
        self.retriever, self.llm, self.settings = retriever, llm, settings

    def ask(self, question: str) -> dict:
        queries = [question]
        if self.settings.multi_query:
            try:
                queries += self.llm.rewrite(question)
            except Exception:  # rewriting is optional; search with the original
                log.warning("query rewrite failed", exc_info=True)

        hits = self.retriever.retrieve(queries)
        hits = [(d, s) for d, s in hits if s >= self.settings.min_score]
        if not hits:
            return {"answer": NOT_FOUND, "grounded": False, "sources": []}

        answer = self.llm.answer(question, [d.page_content for d, _ in hits])
        cited: set[int] = set()

        def check(match):
            n = int(match.group(1))
            if 1 <= n <= len(hits):
                cited.add(n)
                return match.group(0)
            return ""  # drop citations that point to nothing

        answer = re.sub(r"\[(\d+)\]", check, answer).strip()
        sources = [{
            "id": n, "file": d.metadata["source"], "page": d.metadata["page"],
            "score": round(float(s), 3), "text": d.page_content,
        } for n, (d, s) in enumerate(hits, start=1) if n in cited]
        return {"answer": answer or NOT_FOUND, "grounded": bool(sources), "sources": sources}
