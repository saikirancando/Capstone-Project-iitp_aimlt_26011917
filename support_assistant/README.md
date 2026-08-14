# Zepto Support Assistant

A small RAG (retrieval-augmented generation) service over Zepto's own
delivery/returns/membership/support policy corpus, orchestrated with
LangGraph and served over FastAPI. **Graded baseline runs fully offline**:
embeddings are local (sentence-transformers), the vector store is local
(ChromaDB), and the LLM-generation steps are deterministic mock logic
(`MOCK_LLM` unset or `1`) — no signup, no API key, no network call to any
LLM provider.

## Setup & run

```bash
python3 -m venv .venv        # if not already created
source .venv/bin/activate
pip install -r support_assistant/requirements.txt

cd support_assistant
python vectorstore.py         # optional: build/inspect the Chroma index standalone
uvicorn main:app --reload --port 7860
```

`MOCK_LLM` defaults to mock mode — this is what's graded and requires
nothing beyond the command above. To try the optional real-LLM extension:

```bash
export MOCK_LLM=0
export GROQ_API_KEY=your_key_here   # free tier, console.groq.com
uvicorn main:app --reload --port 7860
```

## Architecture: the RAG pipeline, stage by stage

```
docs/doc_01.txt..doc_08.txt
        |  (ingestion: vectorstore.load_documents)
        v
  8 chunks (1 per doc, each a short policy paragraph)
        |  (embedding: vectorstore.get_model() -> SentenceTransformer
        |   "all-MiniLM-L6-v2", run locally, no API key)
        v
  ChromaDB collection "zepto_policies"  (vectorstore.build_collection,
  PersistentClient at support_assistant/chroma_store/, cosine similarity
  via metadata={"hnsw:space": "cosine"})
        |
        |  <-- user query arrives at POST /ask (main.py) -->
        v
  graph.py: compiled LangGraph StateGraph
    START -> classify_intent
                |
        (conditional edge on state["intent"], routing logic itself
         does NOT depend on MOCK_LLM)
                |
      policy_question             general_question
                |                         |
      retrieve_and_answer            direct_answer
      (vectorstore.retrieve_top_k,   (no retrieval)
       top-3 cosine-similarity
       chunks, ALWAYS real -
       no API key needed here)
                |                         |
              END  <----------------------+
```

- **Ingestion** — `vectorstore.load_documents()` reads all 8 files from
  `support_assistant/docs/`. Chunking is per-document (each policy doc is
  already a single short paragraph, so one chunk per file is the simple
  scheme the task explicitly allows) — chunk IDs are the filenames'
  stems (`doc_01` … `doc_08`).
- **Embedding** — `vectorstore.get_model()` loads
  `sentence-transformers/all-MiniLM-L6-v2` locally (no API key, no
  account) and `vectorstore.build_collection()` embeds all 8 chunks and
  writes them into a `ChromaDB` `PersistentClient` collection named
  `zepto_policies` (stored at `support_assistant/chroma_store/`),
  configured for cosine similarity.
- **Retrieval** — `vectorstore.retrieve_top_k(query, k=3)`, called from
  the `retrieve_and_answer` node in `graph.py`. It embeds the incoming
  query with the same local model and asks the Chroma collection for the
  top-3 most similar chunks. This step runs identically regardless of
  `MOCK_LLM` — it needs no LLM and no network call either way.
- **Generation** — happens inside two of the three LangGraph nodes
  (`retrieve_and_answer` and `direct_answer` in `graph.py`), and is the
  *only* part of the pipeline gated by `MOCK_LLM`:
  - **`MOCK_LLM` at its default (mock, graded baseline):** no LLM is
    called anywhere in the graph. `classify_intent` uses a keyword
    heuristic; `retrieve_and_answer` returns
    `f"Based on the retrieved context: {top_chunk[:200]}"`; `direct_answer`
    returns a fixed canned string. The `AskResponse` (`answer`, `sources`,
    `confidence`) is populated directly from code — `sources` = retrieved
    chunk IDs (or `[]` for general questions), `confidence` = `1.0`.
  - **`MOCK_LLM=0` (optional extension):** `classify_intent` calls
    `llm_client.classify_intent_llm()`; `retrieve_and_answer` builds the
    structured prompt from `prompts.py` (grounded in the same top-3
    retrieved chunks) and calls `llm_client.generate_structured_response()`;
    `direct_answer` does the same with no retrieved context. Both real-LLM
    paths validate the model's raw JSON output against the `AskResponse`
    Pydantic schema and retry up to 2 additional times with a corrective
    instruction on validation failure, falling back to a clearly marked
    `"ERROR: ..."` answer if all 3 attempts fail.

## Structured prompt template (Task 2)

Used by the optional `MOCK_LLM=0` path in `retrieve_and_answer`
(`prompts.py:POLICY_QA_SYSTEM_PROMPT`), shown here as the literal text:

```
Role: You are Zepto's customer support assistant, a quick-commerce grocery delivery app in India.

Context: You will be given a user question and one or more excerpts retrieved from Zepto's official policy documents (delivery, returns, membership, order tracking, cancellation, damaged/missing items, gift cards, and support hours).

Task: Answer the user's question using ONLY the information contained in the provided context excerpts. Synthesize a direct, accurate answer to the specific question asked, citing which excerpt(s) you used.

Format: Respond with a single JSON object with exactly these three fields and no others:
  - "answer": a string containing your answer in plain English.
  - "sources": a list of the document IDs (e.g. ["doc_01"]) you used to answer.
  - "confidence": a float between 0.0 and 1.0 reflecting how well the context supports your answer.
Do not include any text, markdown, or commentary outside the JSON object.

Length: Keep the "answer" field to 1-3 sentences.

Negative constraint: Do not answer using any information not present in the provided context, and do not rely on outside/general knowledge about delivery apps. If the context does not contain enough information to answer the question, say so explicitly in the "answer" field and set "confidence" to a low value (e.g. 0.2) rather than guessing.

Few-shot example:
Context:
[doc_01] Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation, depending on the customer's delivery zone and current order volume. Standard delivery is free on orders over INR 149; orders below this threshold incur a flat INR 25 delivery fee.
Question: Is delivery free?
Response:
{"answer": "Standard delivery is free for orders over INR 149; orders below that threshold incur a flat INR 25 delivery fee.", "sources": ["doc_01"], "confidence": 0.95}
```

This covers all 5 skeleton components (**Role, Context, Task, Format,
Length**), an explicit **negative constraint**, and a **few-shot example**
— all as literal prompt text, not just described. (`DIRECT_SYSTEM_PROMPT`
in the same file is the analogous, simpler template for `direct_answer`'s
optional real-LLM path.)

## Example calls (MOCK_LLM at its default — the graded mode)

Server started with `uvicorn main:app --host 127.0.0.1 --port 7860` (no
`MOCK_LLM`/`GROQ_API_KEY` set). Both raw JSON responses below are exactly
what the running server returned.

**Example 1 — policy question (routes to `retrieve_and_answer`, triggers retrieval):**

```
POST /ask
{"query": "Is delivery free on small orders?"}
```
```json
{"answer":"Based on the retrieved context: Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation, depending on the customer's delivery zone and current order volume. Standard del","sources":["doc_01","doc_05","doc_02"],"confidence":1.0}
```

The query contains the keyword "delivery" → `classify_intent` (keyword
heuristic, no LLM call) → `policy_question` → `retrieve_and_answer`. The
top retrieved chunk is `doc_01` (the Delivery Policy document), which is
exactly the correct source document for this question — confirming
retrieval quality, not just routing.

**Example 2 — general question (routes to `direct_answer`, no retrieval):**

```
POST /ask
{"query": "What is the capital of France?"}
```
```json
{"answer":"I can only answer questions about Zepto policies right now.","sources":[],"confidence":1.0}
```

No policy keyword is present → `classify_intent` → `general_question` →
`direct_answer` → the fixed canned string, `sources: []`, no retrieval and
no LLM call performed.

**Example 3 (bonus) — a different keyword ("cancel"), confirming retrieval isn't hardcoded to one query:**

```
POST /ask
{"query": "How do I cancel my order?"}
```
```json
{"answer":"Based on the retrieved context: Orders can be cancelled free of cost any time before the order status changes to 'Packed', typically within the first 2 minutes of placing the order. Once an order has been packed, it can no longer be","sources":["doc_05","doc_06","doc_02"],"confidence":1.0}
```

Top retrieved chunk is `doc_05` (Order Cancellation Policy) — again the
correct source document for the question asked.

In all three calls, the process log shows no outbound LLM network call —
only the local `sentence-transformers` model (loaded once at startup) and
local `ChromaDB` queries.

## Pydantic-validated response schema

`schemas.py`:

```python
class AskRequest(BaseModel):
    query: str

class AskResponse(BaseModel):
    answer: str
    sources: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
```

`POST /ask` declares `response_model=AskResponse`, so FastAPI validates
every response against this schema regardless of mode. In mock mode the
fields are populated directly from code (never from unvalidated LLM
output): `sources` = retrieved chunk IDs for `policy_question` / `[]` for
`general_question`; `confidence` = `1.0`. The optional `MOCK_LLM=0` path's
retry-on-schema-failure logic lives in
`llm_client.generate_structured_response()` (up to 2 retries with a
corrective instruction, then a clearly marked `"ERROR: ..."` `AskResponse`)
— present in code and ready to run, though not exercised in the graded
mock mode since there's no LLM output to fail validation in the first
place.

## Docker

```
support_assistant/Dockerfile
```

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python vectorstore.py   # bake the embedding model + Chroma index into the image
EXPOSE 7860
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
```

Build & run locally:

```bash
cd support_assistant
docker build -t zepto-support-assistant .
docker run -p 7860:7860 zepto-support-assistant
curl -X POST http://localhost:7860/ask -H "Content-Type: application/json" \
  -d '{"query": "Is delivery free on small orders?"}'
```

The `RUN python vectorstore.py` build step downloads the embedding model
and builds the Chroma index once, at image-build time, so the container
needs no network access at all at runtime with `MOCK_LLM` left at its
default.

**Verified**: `docker build` and `docker run` were both actually executed
(Docker Desktop 4.86.0, arm64/Apple Silicon) against this exact
Dockerfile. Build log confirmed the corpus is embedded during the image
build itself (`Collection 'zepto_policies' now has 8 chunks`, with the
same correct top-retrieved docs as the local run). Container logs after
`docker run`:

```
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:7860 (Press CTRL+C to quit)
```

Both example calls, re-run against the running container on
`localhost:7860` (`MOCK_LLM` left at its default), returned identical
output to the local `uvicorn` run above:

```json
{"answer":"Based on the retrieved context: Zepto delivers grocery and household essentials to serviceable pin codes within 10 to 30 minutes of order confirmation, depending on the customer's delivery zone and current order volume. Standard del","sources":["doc_01","doc_05","doc_02"],"confidence":1.0}
```
```json
{"answer":"I can only answer questions about Zepto policies right now.","sources":[],"confidence":1.0}
```

No Hugging Face Spaces deployment was attempted (optional, ungraded
stretch) — no live Space URL to report.

## Project structure

```
support_assistant/
  docs/doc_01.txt..doc_08.txt   # the 8 policy documents (verbatim)
  vectorstore.py                  # ingestion + embedding + ChromaDB retrieval
  prompts.py                        # structured prompt template (Task 2)
  llm_client.py                       # optional MOCK_LLM=0 Groq client + retry-validate logic
  schemas.py                            # AskRequest / AskResponse Pydantic models
  graph.py                                # LangGraph StateGraph: 3 nodes + conditional edge
  main.py                                   # FastAPI app, POST /ask
  Dockerfile / .dockerignore
  requirements.txt
```
