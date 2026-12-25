# RAG Question-Answering API

Ask questions about a folder of markdown notes and get an answer with cited sources.

**Stack:** Python, FastAPI, BM25, TF-IDF, reciprocal rank fusion, any OpenAI-compatible LLM, pytest, Docker

```
question -> retrieve (BM25 + char TF-IDF, optional embeddings) -> fuse rankings
         -> top passages -> LLM prompt with citations -> answer + sources
```

## Run

```bash
pip install -r requirements-dev.txt
uvicorn rag.api:app --reload      # http://127.0.0.1:8000/docs
python -m eval.evaluate
pytest -q
```

Without an LLM the API returns the best passage ("extractive" mode).
For generated answers set the variables in `.env.example` in your terminal.
To use your own documents, replace the files in `docs/`.

Optional semantic search:

```bash
pip install -r requirements-dense.txt
python -m eval.evaluate --dense
RAG_DENSE=1 uvicorn rag.api:app      # PowerShell: $env:RAG_DENSE="1"
```

## Retrieval results (33 questions, 22 passages)

| Retriever | hit@1 | hit@3 | MRR |
|---|---|---|---|
| BM25 | 0.79 | 0.91 | 0.86 |
| Character TF-IDF | 0.88 | 1.00 | 0.93 |
| Hybrid (both) | 0.82 | 1.00 | 0.90 |

The hybrid does **not** beat TF-IDF alone at rank 1 here. It is kept because both put the
right file in the top 3, which is what the LLM receives.

## Limitations
- A tiny, hand-written corpus and question set: these numbers do not predict performance on real documents.
- Only retrieval is measured, not the quality of generated answers.
- Keyword search needs the question and notes in the same language.
- The embedding backend is tested with a stand-in encoder; the real model is not benchmarked yet.
