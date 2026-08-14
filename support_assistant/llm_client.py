"""Real-LLM client for the optional MOCK_LLM=0 extension (Groq free tier).
Never imported/called when MOCK_LLM is at its default (mock) - the graded
baseline in graph.py doesn't touch this module at all.
"""
import json
import os

from pydantic import ValidationError

from schemas import AskResponse

GROQ_MODEL = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")

_groq_client = None


def get_groq_client():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        _groq_client = Groq(api_key=os.environ["GROQ_API_KEY"])
    return _groq_client


def _call_groq(system_prompt: str, user_prompt: str) -> str:
    client = get_groq_client()
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
    )
    return completion.choices[0].message.content


def classify_intent_llm(query: str) -> str:
    """Optional MOCK_LLM=0 replacement for the keyword heuristic."""
    system_prompt = (
        "Classify the user's question as exactly one word: either "
        "'policy_question' if it concerns Zepto's delivery, returns, "
        "refunds, membership, order tracking, cancellation, damaged/missing "
        "items, gift cards, or support hours policies, or 'general_question' "
        "otherwise. Respond with only that one word, nothing else."
    )
    raw = _call_groq(system_prompt, query)
    label = raw.strip().lower()
    return label if label in ("policy_question", "general_question") else "general_question"


def generate_structured_response(system_prompt: str, user_prompt: str, max_retries: int = 2) -> AskResponse:
    """Call the LLM and validate its JSON output against AskResponse. Retries
    up to `max_retries` additional times with a corrective instruction before
    giving up and returning a clearly marked error AskResponse. Only ever
    reached when MOCK_LLM=0 - the mock path populates AskResponse directly
    from code and never calls this."""
    prompt = user_prompt
    last_error = None
    for _ in range(max_retries + 1):
        raw = _call_groq(system_prompt, prompt)
        try:
            data = json.loads(raw)
            return AskResponse.model_validate(data)
        except (json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            prompt = (
                f"{user_prompt}\n\n"
                f"Your previous response was invalid ({exc}). Respond with "
                f"ONLY a single valid JSON object with exactly the fields "
                f'"answer" (string), "sources" (list of strings), and '
                f'"confidence" (float 0.0-1.0). No other text.'
            )

    return AskResponse(
        answer=(
            f"ERROR: failed to generate a valid structured response after "
            f"{max_retries + 1} attempts ({last_error})."
        ),
        sources=[],
        confidence=0.0,
    )
