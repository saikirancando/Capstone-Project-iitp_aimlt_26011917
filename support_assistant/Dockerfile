FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Pre-download the embedding model and pre-build the Chroma index at build
# time, so the container is fully self-contained and needs no network call
# at runtime (MOCK_LLM defaults to mock mode, so no LLM network call is
# needed at runtime either).
RUN python vectorstore.py

EXPOSE 7860

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "7860"]
