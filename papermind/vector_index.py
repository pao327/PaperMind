"""Store and reopen a dense vector index and its positional metadata."""

import json
from pathlib import Path
from uuid import uuid4

import faiss
import numpy as np

from .pipeline import write_jsonl


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def save_bundle(output: Path, vectors, index, mapping, config, smoke):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Use the output parent's normal inherited permissions for the published files.
    staged = output.parent / f".papermind-{uuid4().hex}"
    staged.mkdir()
    try:
        np.save(staged / "vectors.npy", vectors, allow_pickle=False)
        faiss.write_index(index, str(staged / "index.faiss"))
        write_jsonl(staged / "mapping.jsonl", mapping)
        config["artifact_bytes"] = {
            name: (staged / name).stat().st_size
            for name in ("vectors.npy", "index.faiss", "mapping.jsonl")
        }
        for name, value in (("run.json", config), ("smoke.json", smoke)):
            (staged / name).write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
        load_bundle(staged)
        staged.rename(output)
    finally:
        if staged.exists():
            for path in staged.iterdir():
                path.unlink()
            staged.rmdir()


def load_bundle(directory: Path):
    vectors = np.load(directory / "vectors.npy", allow_pickle=False)
    index = faiss.read_index(str(directory / "index.faiss"))
    mapping = read_jsonl(directory / "mapping.jsonl")
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))

    if (not isinstance(index, faiss.IndexFlatIP) or index.metric_type != faiss.METRIC_INNER_PRODUCT
            or vectors.dtype != np.float32 or vectors.shape != (index.ntotal, index.d)
            or vectors.shape != (config["chunk_count"], config["dimension"])):
        raise ValueError("FAISS index, vectors and run configuration disagree.")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Stored vectors are not finite unit vectors.")
    positions = [row["index_position"] for row in mapping]
    chunk_ids = [row["chunk"]["chunk_id"] for row in mapping]
    if positions != list(range(index.ntotal)) or len(set(chunk_ids)) != index.ntotal:
        raise ValueError("Invalid FAISS position or duplicate chunk ID.")
    if not np.array_equal(index.reconstruct_n(0, index.ntotal), vectors):
        raise ValueError("FAISS rows differ from vectors.npy.")
    return vectors, index, mapping, config


def search(index, mapping, query_vectors, top_k):
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    scores, positions = index.search(query_vectors, min(top_k, index.ntotal))
    return [
        [
            {"score": float(score), **mapping[int(position)]}
            for score, position in zip(row_scores, row_positions)
        ]
        for row_scores, row_positions in zip(scores, positions)
    ]
