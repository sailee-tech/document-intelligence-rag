"""Hugging Face models. Imported lazily so tests run without downloading them."""
from langchain_core.embeddings import Embeddings


class HFEmbeddings(Embeddings):
    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(name)

    def embed_documents(self, texts):
        return self.model.encode(texts, normalize_embeddings=True).tolist()

    def embed_query(self, text):
        return self.embed_documents([self.QUERY_PREFIX + text])[0]


class CrossEncoderReranker:
    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(name)

    def score(self, query: str, passages: list[str]) -> list[float]:
        import torch
        pairs = [(query, p) for p in passages]
        return self.model.predict(pairs, activation_fn=torch.nn.Sigmoid()).tolist()
