"""Small fake models so tests are fast, offline and deterministic."""
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.generator import Extractive
from app.main import create_app
from app.retriever import tokenize

SAMPLE = Path(__file__).parents[1] / "data/sample/acme_handbook.pdf"


class FakeEmbeddings(Embeddings):
    def embed_query(self, text):
        v = [0.0] * 256
        for t in tokenize(text):
            v[int(hashlib.md5(t.encode()).hexdigest(), 16) % 256] += 1
        norm = sum(x * x for x in v) ** 0.5 or 1
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]


class FakeReranker:
    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / (len(q) or 1) for p in passages]


@pytest.fixture
def settings(tmp_path):
    return Settings(_env_file=None, storage_dir=str(tmp_path), llm_provider="extractive")


@pytest.fixture
def client(settings):
    app = create_app(settings, FakeEmbeddings(), FakeReranker(), Extractive())
    with TestClient(app) as c:
        yield c


@pytest.fixture
def loaded(client):
    client.post("/documents", files={"file": ("acme_handbook.pdf", SAMPLE.read_bytes())})
    return client
