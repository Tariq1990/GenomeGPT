#!/usr/bin/env python
"""
Download open-access research papers as PDFs for RAG knowledge bases.

Data source:
- Europe PMC Search API (no API key required)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


EUROPE_PMC_SEARCH_URL = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
DEFAULT_QUERIES = [
    "retrieval augmented generation biomedical",
    "RAG clinical question answering",
    "genomic foundation models healthcare",
    "type 2 diabetes genomics machine learning",
    "medical literature retrieval LLM",
]


@dataclass
class Paper:
    title: str
    year: str
    journal: str
    authors: str
    doi: str
    pmid: str
    pmcid: str
    source: str
    pdf_url: str
    id_for_name: str
    query: str


def build_europe_pmc_query(base_query: str, from_year: int, to_year: int) -> str:
    parts = [
        f"({base_query})",
        "OPEN_ACCESS:y",
        f"PUB_YEAR:[{from_year} TO {to_year}]",
    ]
    return " AND ".join(parts)


def fetch_json(url: str, timeout: int = 30) -> Dict:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "rag-paper-downloader/1.0 (+https://example.local)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def pick_pdf_url(item: Dict) -> Optional[str]:
    full_text_urls = item.get("fullTextUrlList", {}).get("fullTextUrl", [])
    if isinstance(full_text_urls, dict):
        full_text_urls = [full_text_urls]

    for ft in full_text_urls:
        url = ft.get("url", "")
        style = (ft.get("documentStyle") or "").lower()
        if url.lower().endswith(".pdf") or "pdf" in style:
            return url

    pmcid = (item.get("pmcid") or "").strip()
    if pmcid:
        return f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/pdf/"
    return None


def safe_filename(text: str, max_len: int = 140) -> str:
    text = re.sub(r"[^\w\-. ]+", "", text, flags=re.UNICODE)
    text = re.sub(r"\s+", "_", text).strip("._")
    if not text:
        text = "paper"
    return text[:max_len]


def iter_search_results(
    query: str,
    max_results: int,
    timeout: int,
    sleep_seconds: float,
) -> Iterable[Dict]:
    page = 1
    yielded = 0
    page_size = 100 if max_results > 100 else max_results

    while yielded < max_results:
        params = {
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": page_size,
            "page": page,
        }
        url = f"{EUROPE_PMC_SEARCH_URL}?{urllib.parse.urlencode(params)}"
        data = fetch_json(url, timeout=timeout)
        items = data.get("resultList", {}).get("result", [])
        if not items:
            break

        for item in items:
            yield item
            yielded += 1
            if yielded >= max_results:
                break

        page += 1
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)


def make_paper(item: Dict, query: str) -> Optional[Paper]:
    pdf_url = pick_pdf_url(item)
    if not pdf_url:
        return None

    title = (item.get("title") or "").strip()
    year = str(item.get("pubYear") or "")
    journal = (item.get("journalTitle") or "").strip()
    authors = (item.get("authorString") or "").strip()
    doi = (item.get("doi") or "").strip()
    pmid = (item.get("pmid") or "").strip()
    pmcid = (item.get("pmcid") or "").strip()
    source = (item.get("source") or "").strip()
    name_id = doi or pmcid or pmid or source
    if not title or not name_id:
        return None

    return Paper(
        title=title,
        year=year,
        journal=journal,
        authors=authors,
        doi=doi,
        pmid=pmid,
        pmcid=pmcid,
        source=source,
        pdf_url=pdf_url,
        id_for_name=name_id,
        query=query,
    )


def dedupe_key(p: Paper) -> str:
    if p.doi:
        return f"doi:{p.doi.lower()}"
    if p.pmcid:
        return f"pmcid:{p.pmcid.lower()}"
    if p.pmid:
        return f"pmid:{p.pmid.lower()}"
    return f"title:{p.title.lower()}"


def download_file(url: str, dest: Path, timeout: int = 30) -> bool:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "rag-paper-downloader/1.0 (+https://example.local)",
            "Accept": "application/pdf,*/*;q=0.9",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            content_type = (resp.headers.get("Content-Type") or "").lower()
            data = resp.read()
            if (not data.startswith(b"%PDF")) and ("pdf" not in content_type):
                return False
            dest.write_bytes(data)
            return True
    except Exception:
        return False


def save_metadata(out_dir: Path, rows: List[Dict]) -> None:
    jsonl_path = out_dir / "metadata.jsonl"
    csv_path = out_dir / "metadata.csv"

    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = [
        "query",
        "title",
        "year",
        "journal",
        "authors",
        "doi",
        "pmid",
        "pmcid",
        "source",
        "pdf_url",
        "local_path",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download open-access papers as PDFs for RAG."
    )
    parser.add_argument(
        "--query",
        action="append",
        help="Search query. Repeat for multiple queries.",
    )
    parser.add_argument(
        "--max-per-query",
        type=int,
        default=20,
        help="Maximum papers to process per query (default: 20).",
    )
    parser.add_argument(
        "--from-year",
        type=int,
        default=2018,
        help="Start publication year filter (default: 2018).",
    )
    parser.add_argument(
        "--to-year",
        type=int,
        default=2026,
        help="End publication year filter (default: 2026).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data") / "research_proposal" / "papers",
        help="Output folder for PDFs and metadata.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.2,
        help="Delay between API pages (default: 0.2).",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Network timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List candidate papers without downloading PDFs.",
    )
    parser.add_argument(
        "--no-default-queries",
        action="store_true",
        help="Do not include built-in default queries.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    queries: List[str] = []
    if not args.no_default_queries:
        queries.extend(DEFAULT_QUERIES)
    if args.query:
        queries.extend(args.query)
    queries = [q.strip() for q in queries if q and q.strip()]
    if not queries:
        print("No queries provided.")
        return 1

    out_dir = args.out_dir
    papers_dir = out_dir / "pdfs"
    papers_dir.mkdir(parents=True, exist_ok=True)

    seen: Set[str] = set()
    metadata_rows: List[Dict] = []
    downloaded = 0
    skipped = 0

    for raw_query in queries:
        epmc_query = build_europe_pmc_query(
            raw_query,
            from_year=args.from_year,
            to_year=args.to_year,
        )
        print(f"\n[Query] {raw_query}")
        for item in iter_search_results(
            epmc_query,
            max_results=args.max_per_query,
            timeout=args.timeout,
            sleep_seconds=args.sleep_seconds,
        ):
            paper = make_paper(item, raw_query)
            if not paper:
                continue

            key = dedupe_key(paper)
            if key in seen:
                continue
            seen.add(key)

            basename = safe_filename(f"{paper.year}_{paper.id_for_name}_{paper.title}")
            local_path = papers_dir / f"{basename}.pdf"

            ok = True
            if args.dry_run:
                print(f"  [DRY-RUN] {paper.title}")
            elif local_path.exists():
                print(f"  [EXISTS] {local_path.name}")
            else:
                ok = download_file(paper.pdf_url, local_path, timeout=args.timeout)
                if ok:
                    print(f"  [DOWNLOADED] {local_path.name}")
                    downloaded += 1
                else:
                    print(f"  [SKIPPED] {paper.title}")
                    skipped += 1

            if ok:
                metadata_rows.append(
                    {
                        "query": paper.query,
                        "title": paper.title,
                        "year": paper.year,
                        "journal": paper.journal,
                        "authors": paper.authors,
                        "doi": paper.doi,
                        "pmid": paper.pmid,
                        "pmcid": paper.pmcid,
                        "source": paper.source,
                        "pdf_url": paper.pdf_url,
                        "local_path": str(local_path).replace("\\", "/"),
                    }
                )

    save_metadata(out_dir, metadata_rows)
    print("\nDone.")
    print(f"Unique papers indexed: {len(metadata_rows)}")
    print(f"PDFs downloaded this run: {downloaded}")
    print(f"Skipped download failures: {skipped}")
    print(f"Metadata: {(out_dir / 'metadata.jsonl').as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
