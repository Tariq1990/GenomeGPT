#!/usr/bin/env python
"""
Build a persisted Chroma vector index from local PDF papers for RAG.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import yaml


def read_config(config_path: Path) -> Dict:
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_defaults(cfg: Dict) -> Tuple[int, int, str]:
    rag_cfg = cfg.get("rag", {})
    chunk_size = int(rag_cfg.get("chunk_size", 1000))
    chunk_overlap = int(rag_cfg.get("chunk_overlap", 200))
    embedding_model = rag_cfg.get("embedding_model", "text-embedding-ada-002")
    return chunk_size, chunk_overlap, embedding_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RAG vector index from PDFs.")
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path("data") / "research_proposal" / "papers" / "pdfs",
        help="Directory containing PDF files (default: data/research_proposal/papers/pdfs).",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=Path("data") / "research_proposal" / "chroma",
        help="Directory to persist Chroma index (default: data/research_proposal/chroma).",
    )
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("phd_novel_model") / "config" / "parameters.yaml",
        help="YAML config path for chunk and embedding defaults.",
    )
    parser.add_argument(
        "--embedding-model",
        default=None,
        help="Override embedding model (e.g. text-embedding-3-small).",
    )
    parser.add_argument(
        "--embedding-provider",
        choices=["openai", "huggingface"],
        default="openai",
        help="Embedding backend (default: openai). Use huggingface for local/no-key setup.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="Override chunk size.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=None,
        help="Override chunk overlap.",
    )
    parser.add_argument(
        "--glob",
        default="**/*.pdf",
        help="PDF glob pattern (default: **/*.pdf).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = read_config(args.config_path)
    default_chunk_size, default_chunk_overlap, default_embedding = resolve_defaults(cfg)

    chunk_size = args.chunk_size if args.chunk_size is not None else default_chunk_size
    chunk_overlap = (
        args.chunk_overlap if args.chunk_overlap is not None else default_chunk_overlap
    )
    embedding_model = args.embedding_model or default_embedding

    if args.embedding_provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        print("Error: OPENAI_API_KEY is not set for openai embeddings.")
        print("Tip: use --embedding-provider huggingface to run without API key.")
        return 1

    pdf_dir = args.pdf_dir
    if not pdf_dir.exists():
        print(f"Error: PDF directory not found: {pdf_dir.as_posix()}")
        return 1

    try:
        from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except Exception:
            from langchain_community.embeddings import HuggingFaceEmbeddings
        try:
            from langchain_chroma import Chroma
        except Exception:
            from langchain_community.vectorstores import Chroma
        from langchain_community.embeddings import OpenAIEmbeddings
        try:
            from langchain_text_splitters import RecursiveCharacterTextSplitter
        except ImportError:
            from langchain.text_splitter import RecursiveCharacterTextSplitter
    except Exception as e:
        print(f"Error importing LangChain dependencies: {e}")
        return 1

    print(f"Loading PDFs from: {pdf_dir.as_posix()}")
    loader = DirectoryLoader(str(pdf_dir), glob=args.glob, loader_cls=PyPDFLoader)
    docs = loader.load()
    if not docs:
        print("No PDF documents found.")
        return 1
    print(f"Loaded pages: {len(docs)}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    print(f"Created chunks: {len(chunks)}")

    args.persist_dir.mkdir(parents=True, exist_ok=True)
    if args.embedding_provider == "openai":
        embeddings = OpenAIEmbeddings(model=embedding_model)
    else:
        # Good local default for semantic search if no model override was provided.
        if args.embedding_model is None:
            embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
        embeddings = HuggingFaceEmbeddings(model_name=embedding_model)

    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(args.persist_dir),
    )
    if hasattr(vectordb, "persist"):
        vectordb.persist()

    print("Index build complete.")
    print(f"Persisted at: {args.persist_dir.as_posix()}")
    print(f"Embedding model: {embedding_model}")
    print(f"Embedding provider: {args.embedding_provider}")
    print(f"Chunking: size={chunk_size}, overlap={chunk_overlap}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
