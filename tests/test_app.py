from app.pipeline import RAGPipeline
from app.retriever import reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    assert reciprocal_rank_fusion([[1, 2, 3], [2, 4]])[0] == 2


def test_upload_and_list(loaded):
    assert loaded.get("/documents").json() == {"documents": ["acme_handbook.pdf"]}


def test_reupload_does_not_duplicate(loaded):
    before = len(loaded.app.state.retriever.chunks)
    from .conftest import SAMPLE
    loaded.post("/documents", files={"file": ("acme_handbook.pdf", SAMPLE.read_bytes())})
    assert len(loaded.app.state.retriever.chunks) == before


def test_answer_cites_correct_page(loaded):
    r = loaded.post("/ask", json={"question": "What is the daily meal limit during business travel?"}).json()
    assert r["grounded"] and "1,200" in r["answer"]
    assert 4 in [s["page"] for s in r["sources"]]


def test_unknown_question_is_refused(loaded):
    r = loaded.post("/ask", json={"question": "Who painted Mona Lisa?"}).json()
    assert not r["grounded"] and r["sources"] == []


def test_invalid_citation_removed(loaded):
    class Liar:
        def rewrite(self, q): raise RuntimeError("down")
        def answer(self, q, p): return "Twenty four days [99]."
    rag = RAGPipeline(loaded.app.state.retriever, Liar(), loaded.app.state.rag.settings)
    r = rag.ask("annual leave days")
    assert "[99]" not in r["answer"] and not r["grounded"]


def test_rejects_non_pdf_and_broken_pdf(client):
    assert client.post("/documents", files={"file": ("a.txt", b"x")}).status_code == 415
    assert client.post("/documents", files={"file": ("a.pdf", b"junk")}).status_code == 422


def test_delete(loaded):
    assert loaded.delete("/documents/acme_handbook.pdf").status_code == 200
    assert loaded.get("/documents").json() == {"documents": []}
