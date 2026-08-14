"""FastAPI wrapper around the LangGraph support-assistant graph.

Run locally:
    uvicorn main:app --reload --port 7860

MOCK_LLM defaults to mock mode (no LLM calls, no API key needed) - this is
the graded baseline. Set MOCK_LLM=0 (and GROQ_API_KEY) to use the optional
real-LLM extension instead.
"""
from fastapi import FastAPI

from graph import ask
from schemas import AskRequest, AskResponse
from vectorstore import build_collection

app = FastAPI(
    title="Zepto Support Assistant",
    description="LangGraph-orchestrated RAG assistant over Zepto's policy corpus.",
)


@app.on_event("startup")
def on_startup():
    # Ensure the corpus is embedded and indexed before the first request.
    build_collection()


@app.get("/")
def root():
    return {"status": "ok", "service": "zepto-support-assistant"}


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(request: AskRequest) -> AskResponse:
    result = ask(request.query)
    return AskResponse(
        answer=result["answer"],
        sources=result["sources"],
        confidence=result["confidence"],
    )
