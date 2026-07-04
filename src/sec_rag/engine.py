"""Core sec-rag engine: corpus ingest, vector index, retrieval, and grounded answer."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Mapping, Sequence

import chromadb
import numpy as np
from fastembed import TextEmbedding
from chromadb.errors import NotFoundError


# Chroma-backed, simple, and explicit.
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class QueryHit:
    chunk_id: str
    text: str
    source: str
    score: float


def chunk_text(text: str, max_tokens: int = 220, overlap: int = 40) -> list[str]:
    """Chunk plain text into fixed overlapping chunks.

    Lazy and explicit: one tokenization pass + sliding window.
    """
    words = text.split()
    if max_tokens <= overlap:
        raise ValueError("max_tokens must be greater than overlap")
    if not words:
        return []

    step = max_tokens - overlap
    chunks: list[str] = []
    for start in range(0, len(words), step):
        chunk_words = words[start : start + max_tokens]
        if not chunk_words:
            continue
        chunks.append(" ".join(chunk_words))
        if start + max_tokens >= len(words):
            break
    return chunks


class SecurityRAGEngine:
    """Small retrieval-and-answer engine for security advisories."""

    def __init__(
        self,
        corpus_dir: str | Path = "data/corpus",
        persist_dir: str | Path = ".chroma",
        collection_name: str = "sec-rag-advisories",
        refuse_threshold: float = 0.42,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.refuse_threshold = float(refuse_threshold)

        self._client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._collection = self._get_or_create_collection(self.collection_name)
        self._embed = TextEmbedding(model_name=EMBEDDING_MODEL)

    def _get_or_create_collection(self, name: str):
        try:
            return self._client.get_collection(name=name)
        except NotFoundError:
            return self._client.create_collection(
                name=name,
                metadata={"hnsw:space": "cosine"},
            )

    def _iter_corpus(self) -> Iterable[tuple[str, str]]:
        for path in sorted(self.corpus_dir.glob("**/*")):
            if path.suffix.lower() not in {".md", ".txt"}:
                continue
            text = path.read_text(encoding="utf-8").strip()
            if not text:
                continue
            yield path.name, text

    def _embed_documents(self, documents: Sequence[str]) -> list[list[float]]:
        vectors = []
        for vec in self._embed.embed(documents):
            arr = np.asarray(vec, dtype=np.float32)
            vectors.append(arr.tolist())
        return vectors

    def build(self, reset: bool = False) -> int:
        """Build or refresh the index.

        Returns number of chunks indexed.
        """
        docs = []
        metadatas = []
        ids = []

        for source, text in self._iter_corpus():
            source_id = source
            for idx, chunk in enumerate(chunk_text(text)):
                docs.append(chunk)
                metadatas.append({"source": source_id, "chunk": str(idx)})
                ids.append(f"{source_id}:{idx}")

        if reset and ids:
            # ponytail: destructive index reset keeps run deterministic for one-hour proof.
            self._client.delete_collection(name=self.collection_name)
            self._collection = self._get_or_create_collection(self.collection_name)

        if not ids:
            raise RuntimeError(f"No corpus files found in {self.corpus_dir}")

        existing_count = self._collection.count()
        if reset:
            if existing_count:
                # fresh and deterministic on replay.
                self._collection.delete(where={"source": {"$ne": ""}})
            existing_ids = set()
        else:
            existing_ids = set(self._collection.get()['ids']) if existing_count else set()

        add_ids = [i for i in ids if i not in existing_ids]
        if not add_ids:
            return existing_count

        id_to_idx = {i: idx for idx, i in enumerate(ids)}
        add_docs = []
        add_meta = []
        add_ids_filtered = []
        for _id in add_ids:
            i = id_to_idx[_id]
            add_ids_filtered.append(_id)
            add_docs.append(docs[i])
            add_meta.append(metadatas[i])

        embeddings = self._embed_documents(add_docs)
        self._collection.add(documents=add_docs, metadatas=add_meta, ids=add_ids_filtered, embeddings=embeddings)
        return existing_count + len(add_docs)

    def query(self, question: str, k: int = 3) -> list[QueryHit]:
        q_vec = self._embed_documents([question])[0]
        result = self._collection.query(
            query_embeddings=[q_vec],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        hits: list[QueryHit] = []
        for idx, doc in enumerate(documents or []):
            meta = metadatas[idx] if metadatas else {}
            dist = distances[idx] if distances else 1.0
            source = meta.get("source", "unknown") if isinstance(meta, dict) else "unknown"
            # Chroma cosine distances are low=close; convert to similarity for a clearer guard.
            score = 1.0 - float(dist)
            hits.append(QueryHit(chunk_id=meta.get("chunk", f"{idx}"), text=str(doc), source=source, score=score))
        return hits

    def answer(self, question: str, k: int = 3) -> dict[str, object]:
        hits = self.query(question, k=k)

        if not hits or hits[0].score < self.refuse_threshold:
            return {
                "answer": "I can’t answer this from the loaded security advisories without inventing. "
                "Load an in-scope source first and ask again.",
                "citations": [],
                "refused": True,
                "hits": [],
            }

        unique_sources = []
        seen = set()
        for hit in hits:
            if hit.source in seen:
                continue
            seen.add(hit.source)
            unique_sources.append(hit.source)

        top_lines = []
        for i, hit in enumerate(hits, 1):
            citation = f"{hit.source}:chunk:{hit.chunk_id}"
            top_lines.append(f"[{i}] {hit.text} ({citation})")

        answer = (
            "I can answer from the advisories. "
            "Use only the retrieved security text: "
            + " ".join(top_lines)
            + " \n\nIf you need a stricter output format, convert this into JSON with fields "
            "{answer, citations, confidence}."
        )

        return {
            "answer": answer,
            "citations": unique_sources,
            "refused": False,
            "hits": [h.__dict__ for h in hits],
        }


def read_queries(path: Path | str) -> list[tuple[str, str | None]]:
    """Load JSONL eval set and normalize expected source values."""
    import json

    p = Path(path)
    data = p.read_text(encoding="utf-8").strip().splitlines()
    rows = []
    for raw in data:
        if not raw.strip():
            continue
        obj = json.loads(raw)
        q = str(obj["question"]).strip()
        exp = obj.get("expected_source")
        expected: str | None = None if exp in ("", None, "none") else str(exp).strip()
        rows.append((q, expected or None))
    return rows
