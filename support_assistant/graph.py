"""LangGraph StateGraph: classify_intent -> (conditional) -> retrieve_and_answer | direct_answer.

Every node's *generation* step branches on the MOCK_LLM environment
variable. MOCK_LLM unset or "1" (the graded, default baseline) never makes
a network/LLM call - only local keyword matching, local embedding, and
canned strings. MOCK_LLM="0" is the optional extension that calls a real
LLM (Groq) instead. The routing logic itself (the conditional edge) does
not depend on MOCK_LLM at all.
"""
import os
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from vectorstore import retrieve_top_k
from prompts import (
    POLICY_QA_SYSTEM_PROMPT, DIRECT_SYSTEM_PROMPT,
    build_policy_qa_prompt, build_direct_prompt,
)

POLICY_KEYWORDS = [
    "delivery", "return", "refund", "membership", "tracking",
    "cancel", "gift card", "support hours",
]


def mock_llm_enabled() -> bool:
    """MOCK_LLM unset, or set to '1' (or anything other than the literal
    '0'), means mock mode - the graded default."""
    return os.environ.get("MOCK_LLM", "1") != "0"


class GraphState(TypedDict):
    query: str
    intent: str
    retrieved_chunks: list[dict]
    answer: str
    sources: list[str]
    confidence: float


# ---------------------------------------------------------------------------
# Node 1: classify_intent
# ---------------------------------------------------------------------------
def classify_intent(state: GraphState) -> GraphState:
    query = state["query"]

    if mock_llm_enabled():
        lowered = query.lower()
        intent = "policy_question" if any(kw in lowered for kw in POLICY_KEYWORDS) else "general_question"
    else:
        from llm_client import classify_intent_llm  # optional extension only
        intent = classify_intent_llm(query)

    return {**state, "intent": intent}


# ---------------------------------------------------------------------------
# Node 2: retrieve_and_answer (policy_question branch)
# ---------------------------------------------------------------------------
def retrieve_and_answer(state: GraphState) -> GraphState:
    # Retrieval always runs for real in both modes - local embedding +
    # ChromaDB need no API key and no network call.
    chunks = retrieve_top_k(state["query"], k=3)
    sources = [c["id"] for c in chunks]

    if mock_llm_enabled():
        top_snippet = chunks[0]["document"][:200] if chunks else ""
        answer = f"Based on the retrieved context: {top_snippet}"
        confidence = 1.0
    else:
        from llm_client import generate_structured_response  # optional extension only
        user_prompt = build_policy_qa_prompt(state["query"], chunks)
        result = generate_structured_response(POLICY_QA_SYSTEM_PROMPT, user_prompt)
        answer = result.answer
        sources = result.sources or sources
        confidence = result.confidence

    return {
        **state,
        "retrieved_chunks": chunks,
        "answer": answer,
        "sources": sources,
        "confidence": confidence,
    }


# ---------------------------------------------------------------------------
# Node 3: direct_answer (general_question branch)
# ---------------------------------------------------------------------------
def direct_answer(state: GraphState) -> GraphState:
    if mock_llm_enabled():
        answer = "I can only answer questions about Zepto policies right now."
        sources: list[str] = []
        confidence = 1.0
    else:
        from llm_client import generate_structured_response  # optional extension only
        user_prompt = build_direct_prompt(state["query"])
        result = generate_structured_response(DIRECT_SYSTEM_PROMPT, user_prompt)
        answer = result.answer
        sources = result.sources
        confidence = result.confidence

    return {**state, "answer": answer, "sources": sources, "confidence": confidence}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------
def route_from_intent(state: GraphState) -> str:
    return "retrieve_and_answer" if state["intent"] == "policy_question" else "direct_answer"


def build_graph():
    builder = StateGraph(GraphState)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("retrieve_and_answer", retrieve_and_answer)
    builder.add_node("direct_answer", direct_answer)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_from_intent,
        {"retrieve_and_answer": "retrieve_and_answer", "direct_answer": "direct_answer"},
    )
    builder.add_edge("retrieve_and_answer", END)
    builder.add_edge("direct_answer", END)

    return builder.compile()


compiled_graph = build_graph()


def ask(query: str) -> GraphState:
    initial_state: GraphState = {
        "query": query, "intent": "", "retrieved_chunks": [],
        "answer": "", "sources": [], "confidence": 0.0,
    }
    return compiled_graph.invoke(initial_state)


if __name__ == "__main__":
    for q in ["Is delivery free on small orders?", "What's your favorite color?"]:
        result = ask(q)
        print(q, "->", result["intent"], "|", result["answer"], "|", result["sources"], "|", result["confidence"])
