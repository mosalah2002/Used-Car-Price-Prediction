"""Run:  uvicorn rag.api:app --reload     (then open http://127.0.0.1:8000/docs)"""

from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag.pipeline import Assistant


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=8)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant()
    yield


app = FastAPI(title="RAG Q&A API", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(app.state.assistant.chunks)}


@app.post("/ask")
def ask(body: Question) -> dict:
    try:
        return app.state.assistant.ask(body.question, body.top_k)
    except (httpx.HTTPError, KeyError) as error:
        raise HTTPException(502, "the language model request failed") from error
