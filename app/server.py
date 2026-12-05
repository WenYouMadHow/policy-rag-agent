"""Local web UI for policy Q&A. Run: python -m app.server

Open http://127.0.0.1:8000
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .chat import answer_to_dict, ask
from .llm import model_name, rewrite_model_name
from .tracing import enabled as langfuse_enabled

STATIC = Path(__file__).resolve().parent / "web" / "static"

app = FastAPI(title="Policy Assistant", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    message_id: str
    answer: str
    model: str
    search_query: str
    refused: bool
    citations: list[dict]
    guardrails: list[str] = []
    trace_id: str | None = None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "answer_model": model_name(),
        "rewrite_model": rewrite_model_name(),
        "langfuse": langfuse_enabled(),
    }


@app.post("/api/chat", response_model=ChatResponse)
def chat(body: ChatRequest) -> ChatResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="question is required")
    try:
        result = ask(question, body.conversation_id)
    except Exception as exc:  # noqa: BLE001 — surface a safe message to the browser
        raise HTTPException(status_code=502, detail=str(exc)[:300]) from exc
    data = answer_to_dict(result)
    return ChatResponse(**data)


def main() -> None:
    import uvicorn

    uvicorn.run("app.server:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()