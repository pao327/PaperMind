"""V2 retrieval, evidence coverage, and answer generation on V1 primitives."""

from contextlib import closing
from hashlib import sha256
from pathlib import Path
import re
import sqlite3
from time import perf_counter
from urllib.parse import urlsplit

import numpy as np

from papermind.embedding import MODEL_REVISION
from papermind.hybrid import BM25, reciprocal_rank_fusion
from papermind.rag import (CitationError, GenerationError, build_messages,
                           construct_context, retrieve, validate_citations)
from papermind.vector_index import build_index
from .stream import complete_stream
from .structure import evidence_text


FOLLOW = re.compile(r"(它|他们|其|那|上述|这篇|该论文|接着|\b(?:it|its|they|their|those|that|the former|the latter)\b)", re.I)
COMPARE = re.compile(r"(比较|对比|区别|分别|\b(?:compare|contrast|versus|vs)\b)", re.I)


def paper_mentions(text, papers):
    matches = []
    for paper in papers:
        title = paper["title"]
        aliases = {title, *re.findall(r"\(([A-Za-z0-9-]+)\)", title)}
        if any(re.search(rf"(?<![A-Za-z0-9]){re.escape(alias)}(?![A-Za-z0-9])", text, re.I)
               for alias in aliases):
            matches.append(paper)
    return matches


def rewrite_question(question, previous, papers):
    if not previous or not FOLLOW.search(question) or paper_mentions(question, papers):
        return question
    titles = [paper["title"] for paper in paper_mentions(previous, papers)]
    if not titles:
        return question
    return f'{" / ".join(titles)} — {question}'


def child_parts(text):
    """Return two overlapping children for ordinary parent chunks."""
    if len(text) <= 560:
        return [text]
    middle = len(text) // 2
    left = max(0, middle - 100)
    right = min(len(text), middle + 100)
    return [text[:right], text[left:]]


def child_candidates(library, mapping, encoder):
    cache = Path(str(library.path) + ".children.sqlite3")
    entries, parents = [], {}
    for item in mapping:
        chunk = item["chunk"]
        for i, text in enumerate(child_parts(chunk["text"])):
            ident = sha256(f'{MODEL_REVISION}:{chunk["chunk_id"]}:{i}:{text}'.encode()).hexdigest()
            parents[ident] = item
            entries.append({"index_position": len(entries), "chunk": {**chunk, "chunk_id": ident, "text": text}})
    keys = [item["chunk"]["chunk_id"] for item in entries]
    with closing(sqlite3.connect(cache, timeout=30)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS child_vectors (id TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        wanted = set(keys)
        rows = {key: blob for key, blob in db.execute("SELECT id,vector FROM child_vectors") if key in wanted}
        missing = [item for item in entries if item["chunk"]["chunk_id"] not in rows]
        if missing:
            texts = [item["chunk"]["text"] for item in missing]
            vectors = encoder.encode(encoder.tokenize(texts), batch_size=8)
            for item, vector in zip(missing, vectors, strict=True):
                key = item["chunk"]["chunk_id"]
                rows[key] = np.asarray(vector, dtype="<f4").tobytes()
                db.execute("INSERT OR IGNORE INTO child_vectors VALUES (?,?)", (key, rows[key]))
    matrix = np.stack([np.frombuffer(rows[key], dtype="<f4") for key in keys])
    return (build_index(matrix), entries, BM25(entries)), parents


def prune_children(library):
    """Remove derived vectors after a library deletion. The cache can be regenerated."""
    Path(str(library.path) + ".children.sqlite3").unlink(missing_ok=True)


def fused_hits(question, encoder, loaded):
    index, mapping, bm25 = loaded
    if not mapping:
        return []
    return reciprocal_rank_fusion(
        (retrieve(question, encoder, index, mapping, 20), bm25.search(question, 20)), 20, 60
    )


def rank_hits(question, library, encoder, reranker, loaded, parent):
    if not loaded[1]:
        return []
    if parent:
        loaded, parents = child_candidates(library, loaded[1], encoder)
    hits = fused_hits(question, encoder, loaded)
    if reranker:
        hits = reranker.rerank(question, hits, 20)
    if not parent:
        return hits
    seen, restored = set(), []
    for hit in hits:
        original = parents[hit["chunk"]["chunk_id"]]
        parent_id = original["chunk"]["chunk_id"]
        if parent_id not in seen:
            seen.add(parent_id)
            restored.append({**hit, **original, "matched_child": hit["chunk"]["text"]})
    return restored


def cover_papers(hits, required, fallback, top_k):
    chosen = []
    for paper in required[:top_k]:
        identity = paper["document_id"]
        candidate = next((hit for hit in hits if hit["chunk"]["document_id"] == identity), None)
        if candidate is None:
            candidate = next(iter(fallback(identity)), None)
        if candidate is not None:
            chosen.append(candidate)
    seen = {hit["chunk"]["chunk_id"] for hit in chosen}
    return (chosen + [hit for hit in hits if hit["chunk"]["chunk_id"] not in seen])[:top_k]


def ask(question, library, encoder, reranker, paper_id=None, client=None, *, previous=None,
        rewrite=True, diversify=True, parent=True, structured=True, on_delta=None, on_status=None):
    started = perf_counter()
    papers = library.list_papers()
    query = rewrite_question(question, previous, papers) if rewrite else question
    if on_status:
        on_status("检索并重排序")
    loaded = library.load(paper_id)
    hits = rank_hits(query, library, encoder, reranker, loaded, parent)
    mentions = paper_mentions(query, papers)
    if diversify and paper_id is None and len(mentions) > 1 and COMPARE.search(query):
        hits = cover_papers(hits, mentions,
                            lambda did: rank_hits(query, library, encoder, reranker, library.load(did), parent), 5)
    sources = construct_context(hits[:5])
    for source, hit in zip(sources, hits, strict=False):
        source["title"] = hit["chunk"]["title"]
        if "matched_child" in hit:
            source["matched_child"] = hit["matched_child"]
    result = {"question": question, "rewritten_question": query,
              "scope": paper_id or "all", "sources": sources,
              "retrieval_seconds": perf_counter() - started, "generation_seconds": None,
              "first_token_seconds": None, "usage": None, "citations": [],
              "status": "retrieval_only", "answer": None}
    if client is None:
        return result
    if not sources:
        answer = ("检索资料中的证据不足，无法回答这个问题。" if re.search(r"[\u3400-\u9fff]", question)
                  else "The retrieved sources do not contain enough evidence to answer this question.")
        return {**result, "status": "abstained", "answer": answer}
    evidence = []
    for item in sources:
        name = item["title"]
        if urlsplit(item["source"]).scheme in ("http", "https"):
            name += f' ({item["source"]})'
        evidence.append({**item, "source": name,
                         "text": evidence_text(item["text"]) if structured else item["text"]})
    # Preserve the original question. Rewritten text is context only for follow-up resolution.
    prompt_question = question if query == question else f"{question}\nResolved reference: {query}"
    if on_status:
        on_status("生成并核验引用")
    started = perf_counter()

    def forward(delta):
        if result["first_token_seconds"] is None:
            result["first_token_seconds"] = perf_counter() - started
        on_delta(delta)

    try:
        messages = build_messages(prompt_question, evidence)
        if on_delta:
            answer, result["usage"] = complete_stream(client, messages, forward)
        else:
            answer, result["usage"] = client.complete(messages)
        result["citations"] = validate_citations(answer, sources)
    except CitationError as error:
        result.update(status="invalid_citations", error=str(error))
    except GenerationError as error:
        result.update(status="api_error", error=str(error))
    else:
        result.update(status="answered" if result["citations"] else "abstained", answer=answer)
    result["generation_seconds"] = perf_counter() - started
    return result
