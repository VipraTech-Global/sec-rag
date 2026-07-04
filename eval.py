#!/usr/bin/env python3
"""Run retrieval eval and the one assertion gate for `sec-rag`.

- precision@k over ~8 labelled pairs
- hard assertion that out-of-corpus asks must be refused
"""

from __future__ import annotations

from pathlib import Path

from src.sec_rag import SecurityRAGEngine
from src.sec_rag.engine import read_queries


def precision_at_k(results: list[str], expected: list[str | None], k: int) -> float:
    """Compute precision@k for labeled source retrieval."""
    if not expected:
        return 0.0
    total = 0
    hit = 0
    for got_sources, exp in zip(results, expected):
        if exp is None:
            continue
        total += 1
        topk = got_sources[:k]
        if exp in topk:
            hit += 1
    return hit / total if total else 0.0


def main() -> int:
    engine = SecurityRAGEngine(corpus_dir=Path("data/corpus"), persist_dir=Path(".chroma"))
    if engine.build(reset=False) == 0:
        print("Build skipped; using existing index")

    labeled = read_queries(Path("eval-queries.jsonl"))
    if not labeled:
        raise RuntimeError("eval-queries.jsonl is empty")

    ks = [3]
    expected = [e for _, e in labeled]
    queries = [q for q, _ in labeled]

    retrieval = []
    for q, exp in labeled:
        hits = engine.query(q, k=3)
        retrieval.append([h.source for h in hits])

        if exp is None:
            response = engine.answer(q, k=3)
            if not response["refused"]:
                raise AssertionError(f"Expected refusal for out-of-corpus question: {q}")

    p_at_3 = precision_at_k(retrieval, expected, k=3)
    print(f"precision@3 = {p_at_3:.3f} ({int(round(p_at_3 * len([e for e in expected if e])))}/" f"{len([e for e in expected if e])}")

    out_of_corpus = next((q for q, exp in labeled if exp is None), None)
    if out_of_corpus:
        out = engine.answer(out_of_corpus, k=3)
        print(f"out_of_corpus_refused = {'yes' if out['refused'] else 'no'}")

    print("eval passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
