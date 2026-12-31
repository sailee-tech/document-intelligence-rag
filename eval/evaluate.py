"""Compares retrieval strategies: python -m eval.evaluate"""
import json
from pathlib import Path

from app.config import Settings
from app.ingest import load_pdf
from app.models import CrossEncoderReranker, HFEmbeddings
from app.retriever import HybridRetriever


def main():
    s = Settings(top_k=3)
    r = HybridRetriever(HFEmbeddings(s.embedding_model), CrossEncoderReranker(s.reranker_model), s)
    r.add(load_pdf(Path("data/sample/acme_handbook.pdf").read_bytes(), "acme_handbook.pdf", s))
    rows = [json.loads(x) for x in Path("eval/questions.jsonl").read_text().splitlines()]

    print("| Strategy | Hit@1 | Hit@3 | MRR |\n|---|---|---|---|")
    for mode in ["dense", "bm25", "hybrid", "full"]:
        ranks = []
        for row in rows:
            pages = [d.metadata["page"] for d, _ in r.retrieve([row["question"]], mode)]
            ranks.append(pages.index(row["page"]) + 1 if row["page"] in pages else 0)
        n = len(rows)
        print(f"| {mode} | {sum(x == 1 for x in ranks)/n:.2f} | {sum(x > 0 for x in ranks)/n:.2f} "
              f"| {sum(1/x for x in ranks if x)/n:.2f} |")


if __name__ == "__main__":
    main()
