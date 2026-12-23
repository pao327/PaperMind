"""Run with python -m papermind."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import tiktoken

from .pipeline import chunk_pages, extract_pages, write_jsonl


def main():
    parser = argparse.ArgumentParser(description="Extract and chunk one PDF.")
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--source", help="Original URL or citation; defaults to file URI.")
    parser.add_argument("--output", type=Path, default=Path("data/output"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()

    if not 0 <= args.overlap < args.size:
        parser.error("Require 0 <= overlap < size.")

    os.environ.setdefault(
        "TIKTOKEN_CACHE_DIR",
        str(Path(__file__).resolve().parents[1] / "data" / "cache" / "tiktoken"),
    )
    encoding = tiktoken.get_encoding("cl100k_base")
    pages = extract_pages(args.pdf, args.source or args.pdf.resolve().as_uri())
    chunks = chunk_pages(pages, encoding, args.size, args.overlap)
    write_jsonl(args.output / "pages.jsonl", pages)
    write_jsonl(args.output / "chunks.jsonl", chunks)

    print(json.dumps({
        "tokenizer": encoding.name,
        "size": args.size,
        "overlap": args.overlap,
        "pages": len(pages),
        "empty_pages": sum(not page["text"].strip() for page in pages),
        "characters": sum(len(page["text"]) for page in pages),
        "document_tokens": chunks[-1]["token_end"] if chunks else 0,
        "chunks": len(chunks),
        "cross_page_chunks": sum(chunk["page_start"] != chunk["page_end"] for chunk in chunks),
        "chunk_size_counts": dict(sorted(Counter(chunk["token_count"] for chunk in chunks).items())),
        "overlap_counts": dict(sorted(Counter(
            left["token_end"] - right["token_start"] for left, right in zip(chunks, chunks[1:])
        ).items())),
    }, indent=2))


if __name__ == "__main__":
    main()
