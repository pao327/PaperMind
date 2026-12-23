"""Build a local dense index or query a saved bundle."""

import argparse
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess
from time import perf_counter

import numpy as np
import torch

from .embedding import (
    DIMENSION, MAX_TOKENS, MODEL_ID, MODEL_REVISION, TOKENIZER_SHA256, WEIGHT_SHA256, DenseEncoder,
)
from .vector_index import build_index, load_bundle, save_bundle, search


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "bge-m3" / MODEL_REVISION
DEFAULT_OUTPUT = ROOT / "data" / "embedding" / "bge-m3-dense-v1"
SMOKE_QUERIES = (
    "How do RAG-Sequence and RAG-Token differ in their use of retrieved documents?",
    "Which retriever and generator does RAG use, and how is the document index built?",
    "On Natural Questions, how does RAG-Sequence compare with the closed-book T5-large model?",
)


def summarize(values):
    return {"min": int(min(values)), "mean": float(np.mean(values)), "max": int(max(values))}


def measure_gpu(device):
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "device_used_bytes": total - free,
        "device_total_bytes": total,
    }


def gpu_driver(device):
    if device.type != "cuda":
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=10,
        )
        return result.stdout.splitlines()[device.index or 0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


def build(args, device):
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    with (args.model_dir / "pytorch_model.bin").open("rb") as handle:
        weight_digest = file_digest(handle, "sha256").hexdigest()
    if weight_digest != WEIGHT_SHA256:
        raise ValueError("Model weights do not match the pinned official BGE-M3 revision.")
    tokenizer_digest = sha256((args.model_dir / "tokenizer.json").read_bytes()).hexdigest()
    if tokenizer_digest != TOKENIZER_SHA256:
        raise ValueError("Tokenizer does not match the pinned official BGE-M3 revision.")
    baseline = args.chunks.read_bytes()
    chunks = [json.loads(line) for line in baseline.splitlines()]
    chunk_ids = [chunk["chunk_id"] for chunk in chunks]
    if not chunk_ids or len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Baseline must contain at least one chunk and unique IDs.")

    before_load = measure_gpu(device)
    started = perf_counter()
    encoder = DenseEncoder(args.model_dir, device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    load_seconds = perf_counter() - started
    loaded = measure_gpu(device)

    started = perf_counter()
    token_rows = encoder.tokenize([chunk["text"] for chunk in chunks])
    special = encoder.tokenizer.num_special_tokens_to_add(pair=False)
    mapping = []
    for position, (chunk, ids) in enumerate(zip(chunks, token_rows, strict=True)):
        bge_content = len(ids) - special
        mapping.append({
            "index_position": position,
            "chunk": chunk,
            "token_lengths": {
                "cl100k_base": chunk["token_count"],
                "bge_m3_content": bge_content,
                "bge_m3_input": len(ids),
                "bge_content_minus_cl100k": bge_content - chunk["token_count"],
                "bge_input_minus_cl100k": len(ids) - chunk["token_count"],
            },
        })
    tokenization_seconds = perf_counter() - started

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    vectors = encoder.encode(token_rows, args.batch_size)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    dense_seconds = perf_counter() - started
    after_dense = measure_gpu(device)
    peak = None
    if device.type == "cuda":
        peak = {
            "allocated_bytes": torch.cuda.max_memory_allocated(device),
            "reserved_bytes": torch.cuda.max_memory_reserved(device),
        }

    started = perf_counter()
    index = build_index(vectors)
    index_seconds = perf_counter() - started
    query_vectors = encoder.encode(encoder.tokenize(list(SMOKE_QUERIES)), args.batch_size)
    smoke = [
        {"query": query, "hits": hits}
        for query, hits in zip(SMOKE_QUERIES, search(index, mapping, query_vectors, 3), strict=True)
    ]
    lengths = [row["token_lengths"] for row in mapping]
    norms = np.linalg.norm(vectors, axis=1)
    config = {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "weights_sha256": weight_digest,
        "tokenizer_class": type(encoder.tokenizer).__name__,
        "tokenizer_sha256": tokenizer_digest,
        "attention_implementation": encoder.model.config._attn_implementation,
        "max_input_tokens": MAX_TOKENS,
        "special_tokens_per_input": special,
        "truncation_enabled": False,
        "truncated_chunks": 0,
        "pooling": "CLS",
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if peak else platform.processor(),
        "compute_capability": torch.cuda.get_device_capability(device) if peak else None,
        "driver_version": gpu_driver(device),
        "model_dtype": str(encoder.dtype).removeprefix("torch."),
        "vectors_dtype": str(vectors.dtype),
        "normalization": "L2",
        "faiss_index": "IndexFlatIP",
        "faiss_device": "cpu",
        "dimension": DIMENSION,
        "chunk_count": len(chunks),
        "batch_size": args.batch_size,
        "baseline_chunks_path": str(args.chunks.resolve()),
        "baseline_chunks_sha256": sha256(baseline).hexdigest(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cuda_runtime": torch.version.cuda,
        "dependencies": {
            package: version(package)
            for package in ("torch", "transformers", "faiss-cpu", "numpy", "sentencepiece",
                            "tokenizers", "huggingface-hub", "safetensors")
        },
        "token_lengths": {name: summarize([row[name] for row in lengths]) for name in lengths[0]},
        "max_norm_error": float(np.max(np.abs(norms - 1))),
        "timings_seconds": {
            "model_load": load_seconds, "tokenization_and_mapping": tokenization_seconds,
            "dense_encoding_and_normalization": dense_seconds, "index_build": index_seconds,
        },
        "gpu_memory": {
            "before_model_load": before_load, "after_model_load": loaded,
            "after_dense": after_dense, "dense_allocator_peak": peak,
        },
    }
    save_bundle(args.output, vectors, index, mapping, config, smoke)
    print(json.dumps(config, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    commands = parser.add_subparsers(dest="command", required=True)
    builder = commands.add_parser("build")
    builder.add_argument("--chunks", type=Path, default=ROOT / "data/output/chunks.jsonl")
    builder.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    query = commands.add_parser("search")
    query.add_argument("text")
    query.add_argument("--index-dir", type=Path, default=DEFAULT_OUTPUT)
    query.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Check the GPU setup or explicitly choose --device cpu.")
    device = torch.device("cuda:0" if args.device == "cuda" else "cpu")
    if args.command == "build":
        build(args, device)
    else:
        _, index, mapping, config = load_bundle(args.index_dir)
        if config["model_revision"] != MODEL_REVISION:
            parser.error("Saved index uses a different model revision.")
        encoder = DenseEncoder(args.model_dir, device)
        vector = encoder.encode(encoder.tokenize([args.text]), args.batch_size)
        print(json.dumps(search(index, mapping, vector, args.top_k)[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
