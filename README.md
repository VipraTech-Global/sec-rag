# sec-rag

`sec-rag` is a minimal, grounded RAG showcase for security advisories.

- Domain: security advisor Q&A for OWASP LLM Top 10 style guidance
- Stack: **FastEmbed + Chroma + Python + optional Azure-OpenAI synthesis step**
- One-hour build slice: corpus → chunk → embed → upsert → query → answer → eval

## What is implemented

- `chunk_text` creates fixed-overlap chunks for retrieval.
- `SecurityRAGEngine.build()` loads local corpus files, embeds chunks, and upserts to Chroma.
- `SecurityRAGEngine.query(q, k)` performs nearest-neighbor retrieval.
- `SecurityRAGEngine.answer(q)` uses citation-or-refuse. If top hit is weak, it refuses.
- `eval.py` computes precision@3 over labeled queries and asserts refusal on out-of-corpus questions.

## Run locally

```bash
python -m pip install -r requirements.txt
python eval.py
```

If you get an empty answer, check corpus path and rebuild index:

```bash
python - <<'PY'
from src.sec_rag import SecurityRAGEngine
engine = SecurityRAGEngine()
print(engine.build(reset=True), 'chunks indexed')
print(engine.answer('What is prompt injection in LLM systems?')['answer'])
PY
```

## Notes

- Production path (deferred stretch): run the same engine against **pgvector** inside Postgres to remove local ANN-file state and simplify multi-service deployment.
- Security note: treat retrieved chunks as untrusted until policy checks pass (injection, allow-lists, redaction, refusal-on-low-score).
