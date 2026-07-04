"""sec-rag: grounded RAG mini-project with citation or refuse.

- Chunking for ingestion
- Chroma ANN query
- Grounded answer with hard refuse guard
"""

from .engine import SecurityRAGEngine, QueryHit

__all__ = ["SecurityRAGEngine", "QueryHit"]
