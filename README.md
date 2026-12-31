# AI-Powered Document Intelligence & RAG Platform
**Python · LangChain · FAISS · Hugging Face · FastAPI**

An end-to-end question answering system for PDF documents, using hybrid retrieval and reranking to give answers with page references.

> The sample handbook is synthetic.

## 1. Business problem
Organisations keep policies, contracts and manuals in long PDFs. Finding one fact is slow,
keyword search misses paraphrases, and a general chatbot may invent an answer that cannot be
checked. **Goal:** answer questions only from the user's documents, show where each answer came
from, and refuse when the documents do not support one.

## 2. Solution overview
- Upload PDF documents through a web page or REST API.
- Extract text page by page and split it into parent and child chunks.
- Search by meaning (FAISS) and by keywords (BM25), then merge and rerank.
- Refuse when the evidence is too weak.
- Return an answer with file and page references.

## 3. Architecture
```mermaid
flowchart TD
  A[PDF] --> B[Page text] --> C[Parent sections] --> D[Child chunks]
  D --> F[(FAISS)]
  D --> G[(BM25)]
  Q[Question] --> R[Multi-query rewrite] --> F & G
  F & G --> H[Reciprocal Rank Fusion] --> P[Parent expansion]
  P --> X[Cross-encoder rerank] --> T{Score above threshold?}
  T -- no --> N[Not found]
  T -- yes --> L[LLM] --> V[Citation check] --> O[Answer + sources]
```

## 4. Demo
### Upload
![Uploaded document](docs/screenshots/02_uploaded.png)

### Cited answer
![Answer with source](docs/screenshots/03_answer.png)

### Refusal
![Question not covered](docs/screenshots/04_refusal.png)

### Short walkthrough
![Demo](docs/demo.gif)

> These screenshots come from the running app in extractive mode with lightweight stand-in models, so the relevance scores are not those of the real reranker.

## 5. Advanced RAG techniques
| Technique | Problem it solves |
|---|---|
| Hybrid search | Dense search misses exact codes such as "EXP-7"; BM25 misses paraphrases |
| Reciprocal Rank Fusion | BM25 and vector scores use different scales, so merge by rank |
| Parent-child chunking | Small chunks match precisely; larger parents give the LLM context |
| Cross-encoder reranking | Reads question and passage together for a finer ordering |
| Multi-query rewriting | Recovers results when the user's wording differs (LLM mode) |
| Relevance threshold | Refuses instead of answering from weak evidence |
| Citation validation | Removes references to passages that do not exist |

## 6. Why these technologies?
| Tool | Used for | Why this one | Alternative |
|---|---|---|---|
| Python | Everything | Main ecosystem for AI | - |
| LangChain | Documents, splitters, FAISS wrapper | Standard interfaces; the RAG logic stays in plain Python | LlamaIndex |
| FAISS | Vector search | Free, local, no server | Qdrant, pgvector |
| rank-bm25 | Keyword search | Tiny and readable | Elasticsearch |
| BGE-small | Embeddings | Small enough for a CPU | Larger BGE or E5 models |
| MiniLM cross-encoder | Reranking | Fast on a CPU | BGE reranker |
| Hugging Face Inference | LLM | Hosted open models, no GPU needed | Ollama |
| pypdf | PDF text | Pure Python | PyMuPDF |
| FastAPI | REST API | Validation and Swagger docs built in | Flask |
| pytest, GitHub Actions, Docker | Quality and delivery | Repeatable checks and setup | - |

## 7. Project structure
```text
├── app/                    # FastAPI app, ingestion, retrieval, generation, web page
├── data/sample/            # Fictional demo PDF
├── docs/screenshots/       # UI screenshots
├── docs/demo.gif           # Short walkthrough
├── docs/INTERVIEW_GUIDE.md
├── eval/                   # Labelled questions and strategy comparison
├── scripts/                # Demo client, PDF and screenshot generators
├── tests/                  # Automated tests
├── .github/workflows/      # CI
├── Dockerfile
├── TEST_RESULTS.txt
└── requirements.txt
```

## 8. Run locally
Python 3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env           # Windows: copy .env.example .env
uvicorn app.main:app --reload
```
Open http://127.0.0.1:8000 (API docs at `/docs`). The first start downloads the models.

**Answer modes.** `extractive` (default) needs no token and quotes matching sentences; it is not
generative. Set `LLM_PROVIDER=huggingface` and `HF_TOKEN` in `.env` for written answers. In that
mode your question and retrieved passages are sent to Hugging Face and its inference providers.
Usage may be limited or billed.

With the server running: `python scripts/demo.py`. The demo handbook is fictional.

## 9. API reference
| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload a PDF |
| GET | `/documents` | List documents |
| DELETE | `/documents/{name}` | Remove a document |
| POST | `/ask` | `{"question": "..."}` |

## 10. Docker
```bash
docker build -t docmind .
docker run -p 8000:8000 --env-file .env docmind
```

## 11. Testing and evaluation
```bash
pytest -q                 # offline, uses fake models
python -m eval.evaluate   # real models: Hit@1, Hit@3, MRR per strategy
```
Paste your evaluation table here after running it. The sample set is tiny, so treat it as a
demonstration and add your own documents and questions.

See `TEST_RESULTS.txt` for the recorded test run.

## 12. Questions to investigate
- Does hybrid search beat dense search on questions containing codes or numbers?
- How much does reranking change Hit@1, and what latency does it add?
- Which relevance threshold best separates answerable from unanswerable questions?

## 13. Limitations and next steps
- No authentication; all users share one index. Do not expose it publicly as is.
- No OCR for scanned PDFs; tables and multi-column layouts may extract poorly.
- The index is rebuilt in memory, which suits small collections only.
- A valid citation number does not prove the passage supports the claim.
- Next: faithfulness evaluation, streaming, per-user collections, a persistent vector database.
