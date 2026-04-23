#!/usr/bin/env python
"""
Generate a cited answer from local RAG index.

Modes:
- ollama (default): uses local Ollama chat API for synthesis.
- extractive: local fallback summary from retrieved chunks only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, List, Tuple


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate cited answers from local RAG index.")
    p.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("data") / "research_proposal" / "chroma",
        help="Chroma persist directory.",
    )
    p.add_argument(
        "--embedding-model",
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Embedding model used to query vector DB.",
    )
    p.add_argument("--query", required=True, help="Question to answer.")
    p.add_argument("--k", type=int, default=3, help="Retrieved chunks count.")
    p.add_argument(
        "--max-context-chars",
        type=int,
        default=900,
        help="Max chars per chunk passed to generator.",
    )
    p.add_argument(
        "--mode",
        choices=["ollama", "gemini", "extractive"],
        default="ollama",
        help="Answer generation mode.",
    )
    p.add_argument(
        "--ollama-model",
        default="llama3.1:8b",
        help="Local Ollama model name.",
    )
    p.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434/api/chat",
        help="Ollama chat endpoint.",
    )
    p.add_argument(
        "--ollama-timeout-seconds",
        type=int,
        default=600,
        help="HTTP timeout for Ollama request in seconds (default: 600).",
    )
    p.add_argument(
        "--ollama-num-predict",
        type=int,
        default=220,
        help="Max generated tokens for Ollama (default: 220).",
    )
    p.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=1024,
        help="Ollama context window tokens (default: 1024). Lower uses less RAM.",
    )
    p.add_argument(
        "--style",
        choices=["concise", "thesis"],
        default="thesis",
        help="Answer style (default: thesis).",
    )
    p.add_argument(
        "--gemini-model",
        default="gemini-2.5-flash",
        help="Gemini model name.",
    )
    p.add_argument(
        "--gemini-api-key",
        default="",
        help="Gemini API key (optional if GEMINI_API_KEY env var is set).",
    )
    p.add_argument(
        "--gemini-timeout-seconds",
        type=int,
        default=120,
        help="HTTP timeout for Gemini request in seconds (default: 120).",
    )
    return p


def load_embeddings(model_name: str) -> Any:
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


def format_context(results: List[Tuple[Any, float]], max_chars: int) -> str:
    parts: List[str] = []
    for i, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "n/a")
        text = (doc.page_content or "").strip().replace("\n", " ")
        text = text[:max_chars]
        parts.append(f"[{i}] source={src} page={page} score={score:.4f}\n{text}")
    return "\n\n".join(parts)


def generate_extractive(results: List[Tuple[Any, float]], query: str) -> str:
    query_terms = set(re.findall(r"[a-zA-Z0-9]+", query.lower()))
    sentences: List[Tuple[int, str, int]] = []

    for i, (doc, _score) in enumerate(results, start=1):
        text = (doc.page_content or "").strip()
        raw = re.split(r"(?<=[.!?])\s+", text)
        for s in raw[:20]:
            s_clean = s.strip().replace("\n", " ")
            if len(s_clean) < 60:
                continue
            terms = set(re.findall(r"[a-zA-Z0-9]+", s_clean.lower()))
            overlap = len(query_terms.intersection(terms))
            if overlap > 0:
                sentences.append((overlap, s_clean, i))

    sentences.sort(key=lambda x: x[0], reverse=True)
    top = sentences[:6]
    if not top:
        return "I could not extract a confident answer from the retrieved chunks."

    body = " ".join([f"{s} [{idx}]" for _, s, idx in top])
    return (
        "Draft answer (extractive, retrieval-only):\n"
        f"{body}\n\n"
        "Citations refer to chunk numbers listed below."
    )


def generate_with_ollama(
    question: str,
    context: str,
    model: str,
    url: str,
    style: str,
    timeout_seconds: int,
    num_predict: int,
    num_ctx: int,
) -> str:
    if style == "thesis":
        system_msg = (
            "You are a PhD research assistant. Use only provided context. "
            "Write an academically toned answer with sections: "
            "Key Findings, Interpretation, Limitations. "
            "Cite evidence using chunk indices like [1], [2]. "
            "Do not invent facts beyond context."
        )
    else:
        system_msg = (
            "You are a research assistant. Use only provided context. "
            "If uncertain, say uncertainty. Cite chunk numbers like [1], [2]."
        )
    user_msg = (
        f"Question:\n{question}\n\n"
        f"Context chunks:\n{context}\n\n"
        "Write a concise answer with citations."
    )

    payload = {
        "model": model,
        "stream": False,
        "options": {
            "num_predict": num_predict,
            "num_ctx": num_ctx,
            "temperature": 0.2,
        },
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    return body.get("message", {}).get("content", "").strip()


def generate_with_gemini(
    question: str,
    context: str,
    model: str,
    style: str,
    api_key: str,
    timeout_seconds: int,
) -> str:
    if not api_key:
        raise RuntimeError("Gemini API key missing. Use --gemini-api-key or GEMINI_API_KEY env var.")
    if style == "thesis":
        system_msg = (
            "You are a PhD research assistant. Use only provided context. "
            "Write sections: Key Findings, Interpretation, Limitations. "
            "Cite evidence using chunk indices like [1], [2]. "
            "Do not invent facts beyond context."
        )
    else:
        system_msg = (
            "You are a research assistant. Use only provided context. "
            "If uncertain, say uncertainty. Cite chunk numbers like [1], [2]."
        )
    prompt = (
        f"{system_msg}\n\n"
        f"Question:\n{question}\n\n"
        f"Context chunks:\n{context}\n\n"
        "Write a concise answer with citations."
    )
    endpoint = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model, safe='')}:generateContent?key={urllib.parse.quote(api_key, safe='')}"
    )
    payload = {
        "contents": [
            {"parts": [{"text": prompt}]}
        ],
        "generationConfig": {"temperature": 0.2},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    candidates = body.get("candidates", [])
    if not candidates:
        raise RuntimeError(f"Gemini returned no candidates: {body}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "\n".join([p.get("text", "") for p in parts if p.get("text")]).strip()
    if not text:
        raise RuntimeError(f"Gemini returned empty text: {body}")
    return text


def print_sources(results: List[Tuple[Any, float]], max_chars: int = 350) -> None:
    print("\nSources:")
    for i, (doc, score) in enumerate(results, start=1):
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "n/a")
        text = (doc.page_content or "").strip().replace("\n", " ")
        print(f"[{i}] score={score:.4f} source={src} page={page}")
        print(text[:max_chars])
        print()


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

    results = run_query(db, args.query, args.k)
    if not results:
        print("No retrieval results found.")
        return 1

    context = format_context(results, args.max_context_chars)

    answer = ""
    if args.mode == "extractive":
        answer = generate_extractive(results, args.query)
    elif args.mode == "gemini":
        try:
            api_key = (args.gemini_api_key or "").strip()
            if not api_key:
                import os
                api_key = os.environ.get("GEMINI_API_KEY", "").strip()
            answer = generate_with_gemini(
                question=args.query,
                context=context,
                model=args.gemini_model,
                style=args.style,
                api_key=api_key,
                timeout_seconds=args.gemini_timeout_seconds,
            )
        except Exception as e:
            print(f"Gemini generation failed ({e}). Falling back to extractive mode.")
            answer = generate_extractive(results, args.query)
    else:
        try:
            answer = generate_with_ollama(
                question=args.query,
                context=context,
                model=args.ollama_model,
                url=args.ollama_url,
                style=args.style,
                timeout_seconds=args.ollama_timeout_seconds,
                num_predict=args.ollama_num_predict,
                num_ctx=args.ollama_num_ctx,
            )
        except urllib.error.URLError as e:
            print(f"Ollama unavailable ({e}). Falling back to extractive mode.")
            answer = generate_extractive(results, args.query)
        except Exception as e:
            print(f"Ollama generation failed ({e}). Falling back to extractive mode.")
            answer = generate_extractive(results, args.query)

    print("\nAnswer:\n")
    print(answer)
    print_sources(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
