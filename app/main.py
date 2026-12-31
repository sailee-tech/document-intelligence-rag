"""FastAPI application."""
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .config import Settings
from .generator import build_llm
from .ingest import load_pdf
from .models import CrossEncoderReranker, HFEmbeddings
from .pipeline import RAGPipeline
from .retriever import HybridRetriever

log = logging.getLogger(__name__)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(settings: Settings | None = None, embeddings=None,
               reranker=None, llm=None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app):
        retriever = HybridRetriever(
            embeddings or HFEmbeddings(settings.embedding_model),
            reranker or CrossEncoderReranker(settings.reranker_model), settings)
        store = Path(settings.storage_dir)
        store.mkdir(parents=True, exist_ok=True)
        for path in sorted(store.glob("*.pdf")):  # re-index saved uploads
            try:
                retriever.add(load_pdf(path.read_bytes(), path.name, settings))
            except Exception:
                log.warning("skipped %s", path.name, exc_info=True)
        app.state.retriever, app.state.store = retriever, store
        app.state.rag = RAGPipeline(retriever, llm or build_llm(settings), settings)
        yield

    app = FastAPI(title="DocMind RAG", lifespan=lifespan)

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / "static" / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/documents")
    def documents(request: Request):
        return {"documents": request.app.state.retriever.sources()}

    @app.post("/documents", status_code=201)
    def upload(file: UploadFile, request: Request):
        name = Path((file.filename or "").replace("\\", "/")).name
        if not name.lower().endswith(".pdf"):
            raise HTTPException(415, "Only PDF files are accepted.")
        limit = settings.max_upload_mb * 1024 * 1024
        data = file.file.read(limit + 1)
        if len(data) > limit:
            raise HTTPException(413, "File is too large.")
        try:
            chunks = load_pdf(data, name, settings)
        except Exception as exc:
            raise HTTPException(422, f"Could not read this PDF: {exc}")
        request.app.state.retriever.add(chunks)
        (request.app.state.store / name).write_bytes(data)
        return {"file": name, "chunks": len(chunks)}

    @app.delete("/documents/{name}")
    def delete(name: str, request: Request):
        if not request.app.state.retriever.remove(name):
            raise HTTPException(404, "No such document.")
        (request.app.state.store / name).unlink(missing_ok=True)
        return {"deleted": name}

    @app.post("/ask")
    def ask(body: Question, request: Request):
        try:
            return request.app.state.rag.ask(body.question)
        except Exception:
            log.exception("ask failed")
            raise HTTPException(502, "Answer generation failed. Check HF_TOKEN and model.")

    return app


app = create_app()
