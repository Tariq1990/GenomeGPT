#!/usr/bin/env python
"""
Query a local Chroma RAG index built from research PDFs.

Default behavior is retrieval-only (no API key required).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, List, Tuple


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Ask questions against local RAG index.")
    p.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("data") / "research_proposal" / "chroma",
        help="Chroma persist directory.",
    )
    p.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model used to query the vector DB.",
    )
    p.add_argument(
        "--query",
        default=None,
        help="Question to ask. If omitted with --interactive, starts prompt loop.",
    )
    p.add_argument(
        "--k",
        type=int,
        default=5,
        help="Number of retrieved chunks (default: 5).",
    )
    p.add_argument(
        "--max-chars",
        type=int,
        default=700,
        help="Max characters to print per chunk.",
    )
    p.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive query loop.",
    )
    return p


def load_embeddings(model_name: str) -> Any:
    # Prefer the new package when available; fall back to community package.
    try:
        from langchain_huggingface import HuggingFaceEmbeddings
    except Exception:
        from langchain_community.embeddings import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(model_name=model_name)


def load_db(persist_dir: Path, embedding_fn: Any) -> Any:
    try:
        from langchain_chroma import Chroma
    except Exception:
        from langchain_community.vectorstores import Chroma

    return Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embedding_fn,
    )


def run_query(db: Any, question: str, k: int) -> List[Tuple[Any, float]]:
    if hasattr(db, "similarity_search_with_relevance_scores"):
        return db.similarity_search_with_relevance_scores(question, k=k)
    if hasattr(db, "similarity_search_with_score"):
        return db.similarity_search_with_score(question, k=k)
    docs = db.similarity_search(question, k=k)
    return [(d, 0.0) for d in docs]


def print_results(question: str, results: List[Tuple[Any, float]], max_chars: int) -> None:
    print(f"\nQuestion: {question}")
    if not results:
        print("No results.")
        return

    print(f"Retrieved chunks: {len(results)}")
    for idx, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "n/a")
        text = (doc.page_content or "").strip().replace("\n", " ")
        text = text[:max_chars]
        print(f"\n[{idx}] score={score:.4f} source={src} page={page}")
        print(text)


def main() -> int:
    args = build_parser().parse_args()
    if not args.persist_dir.exists():
        print(f"Error: persist dir not found: {args.persist_dir.as_posix()}")
        return 1

    try:
        embeddings = load_embeddings(args.embedding_model)
        db = load_db(args.persist_dir, embeddings)
    except Exception as e:
        print(f"Error loading index: {e}")
        return 1

    if args.query:
        results = run_query(db, args.query, args.k)
        print_results(args.query, results, args.max_chars)
        return 0

    if args.interactive:
        print("Interactive RAG retrieval mode. Type 'exit' to quit.")
        while True:
            try:
                q = input("\nrag> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not q:
                continue
            if q.lower() in {"exit", "quit"}:
                break
            results = run_query(db, q, args.k)
            print_results(q, results, args.max_chars)
        return 0

    print("Provide --query \"...\" or run with --interactive.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
