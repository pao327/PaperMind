"""Manage a persistent PDF library and ask cited cross-paper questions."""

import argparse
import getpass
import json
import os
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import torch

from .embedding import DenseEncoder, MODEL_REVISION
from .library import Library, hybrid_search
from .rag import ABSTENTIONS, CitationError, DeepSeek, GenerationError, build_messages, construct_context, validate_citations
from .reranker import CrossEncoder, REVISION


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "data/kb/library.sqlite3"
SMOKE = (
    "Compare what RAG and REALM retrieve and when their retrieval components are trained, citing each paper.",
    "Compare Dense Passage Retrieval and RAG: how does DPR train passage retrieval, and what does RAG change when fine-tuning its retriever and generator?",
    "2025 年诺贝尔文学奖得主是谁？",
)


def ask(question, library, encoder, reranker, paper_id=None, client=None, top_k=5):
    started = perf_counter()
    hits = hybrid_search(question, encoder, reranker, library.load(paper_id), top_k)
    elapsed = perf_counter() - started
    sources = construct_context(hits)
    for source, hit in zip(sources, hits, strict=True):
        source["title"] = hit["chunk"]["title"]
        for key in ("rrf_rank", "input_tokens", "truncated"):
            if key in hit:
                source[key] = hit[key]
    result = {"question": question, "scope": paper_id or "all", "sources": sources,
              "retrieval_seconds": elapsed, "generation_seconds": None,
              "usage": None, "status": "retrieval_only", "answer": None, "citations": []}
    if client is None:
        return result
    if not sources:
        answer = ("检索资料中的证据不足，无法回答这个问题。"
                  if any("\u4e00" <= char <= "\u9fff" for char in question)
                  else "The retrieved sources do not contain enough evidence to answer this question.")
        assert answer in ABSTENTIONS
        return {**result, "status": "abstained", "answer": answer}
    # Use a public source URL when available. Keep private local paths in the local report.
    evidence = [
        {**item, "source": f'{item["title"]} ({item["source"]})'
         if urlsplit(item["source"]).scheme in ("http", "https") else item["title"]}
        for item in sources
    ]
    started = perf_counter()
    try:
        answer, result["usage"] = client.complete(build_messages(question, evidence))
        result["citations"] = validate_citations(answer, sources)
    except CitationError as error:
        result.update(status="invalid_citations", error=str(error))
    except GenerationError as error:
        result.update(status="api_error", error=str(error))
    else:
        result.update(status="answered" if result["citations"] else "abstained", answer=answer)
    result["generation_seconds"] = perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    sub = parser.add_subparsers(dest="command", required=True)
    importer = sub.add_parser("import")
    importer.add_argument("pdf", type=Path)
    importer.add_argument("--title")
    importer.add_argument("--source")
    sub.add_parser("list")
    delete = sub.add_parser("delete")
    delete.add_argument("paper")
    sub.add_parser("verify")
    for name in ("search", "ask", "smoke"):
        query = sub.add_parser(name)
        if name != "smoke":
            query.add_argument("question")
            query.add_argument("--paper")
        if name != "search":
            query.add_argument("--prompt-key", action="store_true")
        query.add_argument("--top-k", type=int, default=5)
        query.add_argument("--report", type=Path)
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(ROOT / "data/cache/tiktoken"))

    library = Library(args.db)
    if args.command == "list":
        output = library.list_papers()
    elif args.command == "delete":
        output = {"status": "deleted", "document_id": library.delete(args.paper)}
    elif args.command == "verify":
        output = library.verify()
    else:
        client = None
        if args.command == "import":
            from hashlib import file_digest
            with args.pdf.open("rb") as handle:
                digest = file_digest(handle, "sha256").hexdigest()
            if library.contains(digest):
                print(json.dumps({"status": "duplicate", "document_id": digest}))
                return
        else:
            if args.report and args.report.exists():
                parser.error("Report already exists. Choose a new file.")
            if not 1 <= args.top_k <= 20:
                parser.error("--top-k must be between 1 and 20.")
        if args.command in ("ask", "smoke"):
            if args.prompt_key and not os.environ.get("DEEPSEEK_API_KEY"):
                os.environ["DEEPSEEK_API_KEY"] = getpass.getpass("DeepSeek API key (hidden): ").strip()
            try:
                client = DeepSeek.from_env()
            except (ValueError, GenerationError) as error:
                parser.error(str(error))
        device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
        if device.type == "cuda" and not torch.cuda.is_available():
            parser.error("CUDA unavailable. Use --device cpu.")
        encoder = DenseEncoder(ROOT / "models/bge-m3" / MODEL_REVISION, device)
        if args.command == "import":
            output = library.import_pdf(args.pdf, encoder, title=args.title, source=args.source)
        else:
            reranker = CrossEncoder(ROOT / "models/bge-reranker-v2-m3" / REVISION, device)
            questions = SMOKE if args.command == "smoke" else (args.question,)
            rows = [
                ask(question, library, encoder, reranker, getattr(args, "paper", None), client, args.top_k)
                for question in questions
            ]
            output = {"database": str(library.path), "generation_model": client.model if client else None,
                      "results": rows}
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                with args.report.open("x", encoding="utf-8") as handle:
                    json.dump(output, handle, ensure_ascii=False, indent=2)
                    handle.write("\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if isinstance(output, dict) and any(row["status"] in ("api_error", "invalid_citations")
                                        for row in output.get("results", [])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
