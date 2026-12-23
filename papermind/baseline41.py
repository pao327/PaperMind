"""Seal and verify the existing PaperMind stage-3 baseline."""

import argparse
import ast
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
from shutil import copy2


ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "baselines/baseline-v1"
CODE = (
    "papermind/__init__.py", "papermind/__main__.py", "papermind/pipeline.py",
    "papermind/embedding.py", "papermind/vector_index.py", "papermind/stage2.py",
    "papermind/rag.py", "papermind/stage3.py",
)
INDEX = "data/embedding/bge-m3-dense-v1"
ARTIFACTS = (
    "data/raw/2005.11401.pdf", "data/output/pages.jsonl", "data/output/chunks.jsonl",
    "data/output/sample_chunks.jsonl", *(f"{INDEX}/{name}" for name in
                                        ("index.faiss", "vectors.npy", "mapping.jsonl", "run.json", "smoke.json")),
    "data/rag/stage3_retrieval_smoke.json", "data/rag/stage3_api_smoke.json",
    "requirements.txt", "requirements-embedding.txt", "requirements-rag.txt",
)


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def code_digest(entries):
    values = {path: entries[path]["sha256"] for path in CODE}
    return sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seal(root, output):
    index_config = json_file(root / INDEX / "run.json")
    smoke = json_file(root / "data/rag/stage3_api_smoke.json")
    model_dir = f"models/bge-m3/{index_config['model_revision']}"
    model_files = tuple(f"{model_dir}/{name}" for name in (
        "config.json", "pytorch_model.bin", "tokenizer.json", "tokenizer_config.json",
        "special_tokens_map.json", "sentencepiece.bpe.model",
    ))
    paths = CODE + ARTIFACTS + model_files
    entries = {
        path: {"sha256": digest(root / path), "bytes": (root / path).stat().st_size,
               "copied": path not in model_files}
        for path in paths
    }
    if (entries[f"{model_dir}/pytorch_model.bin"]["sha256"] != index_config["weights_sha256"]
            or entries[f"{model_dir}/tokenizer.json"]["sha256"] != index_config["tokenizer_sha256"]
            or entries["data/output/chunks.jsonl"]["sha256"] != index_config["baseline_chunks_sha256"]):
        raise ValueError("Stage-2 manifest disagrees with its inputs.")
    tree = ast.parse((root / "papermind/rag.py").read_text(encoding="utf-8"))
    prompt = next(ast.literal_eval(node.value) for node in tree.body
                  if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "SYSTEM_PROMPT"
                          for target in node.targets))
    config = {
        "baseline_id": "baseline-v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "code_version": {"scheme": "sha256-of-sorted-source-file-hashes", "sha256": code_digest(entries)},
        "corpus": {"paper_id": "arxiv:2005.11401v4", "page_coordinates": "canonical pages.jsonl",
                   "tokenizer": "cl100k_base", "chunk_size": 512, "overlap": 64},
        "embedding_and_index": index_config,
        "retrieval": {"top_k": smoke["top_k"], "similarity": "cosine", "query_batch_size": 1},
        "generation": {
            "recorded_model": smoke["generation_model"],
            "code_default_base_url": "https://api.deepseek.com",
            "recorded_endpoint_override": None,
            "endpoint_override_note": "The historical run did not record its effective endpoint.",
            "request_parameters": {"stream": False},
            "provider_defaults": ["temperature", "top_p", "max_tokens", "thinking"],
            "timeout_seconds": 60,
            "system_prompt": prompt,
            "user_message_fields": ["question", "sources"],
            "source_fields": ["citation_id", "source", "page_start", "page_end", "text"],
        },
        "files": entries,
    }
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / "snapshot"
    for path in CODE + ARTIFACTS:
        target = snapshot / path
        target.parent.mkdir(parents=True, exist_ok=True)
        copy2(root / path, target)
    verify_files(root, output, config)
    with (output / "manifest.json").open("x", encoding="utf-8") as handle:
        json.dump(config, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return config


def verify_files(root, output, config):
    for relative, expected in config["files"].items():
        path = (output / "snapshot" if expected["copied"] else root) / relative
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"SHA-256 verification failed: {relative}")
    if code_digest(config["files"]) != config["code_version"]["sha256"]:
        raise ValueError("Code version digest differs from the manifest.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("seal", "verify"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    args = parser.parse_args()
    if args.operation == "seal":
        config = seal(ROOT, args.output)
    else:
        config = json_file(args.output / "manifest.json")
        verify_files(ROOT, args.output, config)
    print(json.dumps({"baseline": config["baseline_id"], "files_verified": len(config["files"]),
                      "code_sha256": config["code_version"]["sha256"]}))


if __name__ == "__main__":
    main()
