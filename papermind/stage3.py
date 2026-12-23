"""Interactive Chinese and English question answering against the existing index."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from .rag import DeepSeek, GenerationError, ask


SMOKE_QUESTIONS = (
    "RAG-Sequence 和 RAG-Token 使用检索文档的方式有什么不同？",
    "论文用什么模型作为检索器和生成器？",
    "How does RAG-Sequence compare with the closed-book T5-large model on Natural Questions?",
    "What happened to Natural Questions accuracy as the number of retrieved documents increased at test time?",
    "2026 年世界杯决赛是哪两支球队参加的，比分是多少？",
)


def display(result):
    if result["answer"] is not None:
        print(result["answer"])
    elif result.get("error"):
        print(result["error"])
    for source in result["sources"]:
        print(
            f'[{source["citation_id"]}] {source["score"]:.6f}  '
            f'pp. {source["page_start"]}–{source["page_end"]}  '
            f'{source["chunk_id"]}  {source["source"]}'
        )
    metrics = {key: result[key] for key in ("status", "retrieval_seconds", "generation_seconds", "usage")}
    print(json.dumps(metrics, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--model", help="DeepSeek generation model name.")
    parser.add_argument("--base-url", help="DeepSeek API base URL.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--question")
    mode.add_argument("--smoke", action="store_true")
    parser.add_argument("--retrieve-only", action="store_true")
    parser.add_argument("--report", type=Path, help="Write the results of --smoke or --question as JSON.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive.")
    if args.report and (not (args.smoke or args.question is not None) or args.report.exists()):
        parser.error("--report needs --smoke or --question and a new output file.")
    if args.question is not None and not args.question.strip():
        parser.error("--question must be nonempty.")
    try:
        client = None if args.retrieve_only else DeepSeek.from_env(args.model, args.base_url)
    except (GenerationError, ValueError) as error:
        parser.error(str(error))

    import torch
    from .embedding import MODEL_REVISION, DenseEncoder
    from .stage2 import DEFAULT_OUTPUT, MODEL_DIR
    from .vector_index import load_bundle

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Explicitly choose --device cpu to run on CPU.")
    started = perf_counter()
    _, index, mapping, config = load_bundle(args.index_dir or DEFAULT_OUTPUT)
    if config["model_revision"] != MODEL_REVISION:
        parser.error("The index uses a different BGE-M3 revision.")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    encoder = DenseEncoder(args.model_dir or MODEL_DIR, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started
    questions = SMOKE_QUESTIONS if args.smoke else (args.question,)
    if args.smoke or args.question is not None:
        results = []
        for question in questions:
            print(f"\n{question}")
            try:
                result = ask(question, encoder, index, mapping, args.top_k, client)
            except ValueError as error:
                parser.error(str(error))
            results.append(result)
            display(result)
        if args.report:
            args.report.parent.mkdir(parents=True, exist_ok=True)
            with args.report.open("x", encoding="utf-8") as handle:
                json.dump(
                    {"device": str(device), "model_revision": MODEL_REVISION,
                     "generation_model": client.model if client else None,
                     "top_k": args.top_k, "load_seconds": load_seconds, "results": results},
                    handle, ensure_ascii=False, indent=2,
                )
                handle.write("\n")
        return int(any(item["status"] in {"api_error", "invalid_citations"} for item in results))

    print("PaperMind 问答 / Q&A。输入 /exit 退出。")
    while True:
        try:
            question = input("\nQ> ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if question == "/exit":
            break
        if question:
            try:
                display(ask(question, encoder, index, mapping, args.top_k, client))
            except ValueError as error:
                print(error)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
