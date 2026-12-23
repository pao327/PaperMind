"""Evaluate ranked chunk IDs against page-local UTF-8 evidence."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
from typing import Protocol

from .pipeline import PAGE_SEPARATOR


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def keyed(rows, field):
    result = {}
    for row in rows:
        key = row[field]
        if not isinstance(key, str) or not key.strip() or key in result:
            raise ValueError(f"Invalid or duplicate {field}: {key!r}")
        result[key] = row
    return result


class AnswerScorer(Protocol):
    def __call__(self, question: dict, observation: dict) -> dict | None:
        """Return a structured score or None for pending human review."""
        ...


def span(row, pages):
    key = (row["paper_id"], row["page"])
    start, end = row["byte_start"], row["byte_end"]
    raw = pages.get(key)
    if (raw is None or type(row["page"]) is not int or row["page"] < 1
            or type(start) is not int or type(end) is not int
            or not 0 <= start < end <= len(raw)):
        raise ValueError(f"Invalid canonical span: {key!r} [{start}, {end})")
    for offset in (start, end):
        if offset < len(raw) and raw[offset] & 0xC0 == 0x80:
            raise ValueError("Span splits a UTF-8 character.")
    if "quote" in row and raw[start:end].decode("utf-8") != row["quote"]:
        raise ValueError(f"Gold quote differs from the canonical page: {key!r}")
    return key, start, end


def baseline_coordinates(snapshot):
    pages = read_rows(snapshot / "data/output/pages.jsonl")
    chunks = read_rows(snapshot / "data/output/chunks.jsonl")
    paper_id = "arxiv:2005.11401v4"
    ids = {row["document_id"] for row in pages}
    if len(ids) != 1 or any(row["document_id"] not in ids for row in chunks):
        raise ValueError("The baseline adapter expects the sealed single-paper corpus.")
    intervals = []
    offset = 0
    for page in pages:
        size = len(page["text"].encode("utf-8"))
        if size:
            intervals.append((page["page"], offset, offset + size))
            offset += size + len(PAGE_SEPARATOR.encode("utf-8"))
    corpus = []
    for chunk in chunks:
        spans = []
        for page, left, right in intervals:
            start, end = max(left, chunk["byte_start"]), min(right, chunk["byte_end"])
            if start < end:
                spans.append({"paper_id": paper_id, "page": page,
                              "byte_start": start - left, "byte_end": end - left})
        corpus.append({"chunk_id": chunk["chunk_id"], "spans": spans})
    return [{"paper_id": paper_id, "page": p["page"], "text": p["text"]} for p in pages], corpus


def metrics_at_k(ranked, relevant, k):
    if type(k) is not int or k < 1:
        raise ValueError("K must be a positive integer.")
    hit_ranks = []
    seen = set()
    for rank, chunk_id in enumerate(ranked[:k], 1):
        if chunk_id in relevant and chunk_id not in seen:
            hit_ranks.append(rank)
        seen.add(chunk_id)
    dcg = sum(1 / math.log2(rank + 1) for rank in hit_ranks)
    ideal_count = min(k, len(relevant))
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return {
        "recall": len(hit_ranks) / len(relevant) if relevant else 0.0,
        "precision": len(hit_ranks) / k,
        "mrr": 1 / hit_ranks[0] if hit_ranks else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
    }


def evaluate(questions, observations, pages, corpus, ks, scorers=None):
    ks = sorted(set(ks))
    if not ks or any(type(k) is not int or k < 1 for k in ks):
        raise ValueError("Provide positive K values.")
    questions = keyed(questions, "question_id")
    observations = keyed(observations, "question_id")
    if not questions or questions.keys() != observations.keys():
        raise ValueError("Questions and observations must have identical nonempty ID sets.")
    canonical = {}
    for page in pages:
        key = page["paper_id"], page["page"]
        if key in canonical:
            raise ValueError(f"Duplicate canonical page: {key!r}")
        canonical[key] = page["text"].encode("utf-8")
    chunks = {
        cid: [span(item, canonical) for item in row["spans"]]
        for cid, row in keyed(corpus, "chunk_id").items()
    }

    output = []
    for qid, question in questions.items():
        answerable = question["answerable"]
        evidence = question["gold_evidence"]
        if (type(answerable) is not bool or not isinstance(evidence, list)
                or bool(evidence) != answerable
                or not isinstance(question["gold_answer"], str)
                or (answerable and not question["gold_answer"].strip())):
            raise ValueError(f"Inconsistent gold annotation for {qid}")
        for field in ("question", "question_type", "source"):
            if not isinstance(question[field], str) or not question[field].strip():
                raise ValueError(f"{qid} requires a nonempty {field}.")
        if any(not isinstance(item.get("quote"), str) or not item["quote"] for item in evidence):
            raise ValueError(f"Each evidence span needs its exact canonical quote: {qid}")
        gold = [span(item, canonical) for item in evidence]
        if len(set(gold)) != len(gold):
            raise ValueError(f"Duplicate evidence spans: {qid}")
        observed = observations[qid]
        if observed.get("question", question["question"]) != question["question"]:
            raise ValueError(f"Question text differs from the run: {qid}")
        sources = observed.get("sources", [])
        ranked = [item["chunk_id"] for item in sources]
        if any(cid not in chunks for cid in ranked):
            raise ValueError(f"Unknown retrieved chunk for {qid}")
        record = {
            "question_id": qid, "question_type": question["question_type"],
            "answerable": answerable, "observation": observed,
            "scores_at_k": None, "relevant_chunk_ids": None, "covered_gold_spans": None,
            "answer_scores": {"human": None, "llm_judge": None},
        }
        if answerable:
            matched = {
                cid: {i for i, (key, start, end) in enumerate(gold)
                      if any(key == ck and cs <= start and ce >= end for ck, cs, ce in spans)}
                for cid, spans in chunks.items()
            }
            relevant = {cid for cid, indices in matched.items() if indices}
            record["relevant_chunk_ids"] = sorted(relevant)
            record["covered_gold_spans"] = len(set().union(*matched.values()))
            record["scores_at_k"] = {}
            for k in ks:
                scores = metrics_at_k(ranked, relevant, k)
                covered = set().union(*(matched[cid] for cid in ranked[:k]))
                scores["evidence_recall"] = len(covered) / len(gold)
                record["scores_at_k"][str(k)] = scores
        for name, scorer in (scorers or {}).items():
            record["answer_scores"][name] = scorer(question, observed)
        output.append(record)

    answerable_rows = [row for row in output if row["answerable"]]
    outside = [row for row in output if not row["answerable"]]
    abstained = sum(row["observation"].get("status") == "abstained" for row in outside)
    answered = sum(row["observation"].get("status") == "answered" for row in outside)
    total = len(outside)
    return {
        "schema_version": 1,
        "retrieval": {
            "answerable_count": len(answerable_rows),
            "zero_qrels_count": sum(not row["relevant_chunk_ids"] for row in answerable_rows),
            "macro": {
                str(k): {name: mean(row["scores_at_k"][str(k)][name] for row in answerable_rows)
                         for name in ("recall", "precision", "mrr", "ndcg", "evidence_recall")}
                for k in ks
            } if answerable_rows else None,
        },
        "out_of_scope": {
            "count": total, "abstained": abstained, "answered": answered,
            "unresolved": total - abstained - answered,
            "abstention_rate_all": abstained / total if total else None,
            "abstention_rate_completed": abstained / (abstained + answered) if abstained + answered else None,
        },
        "questions": output,
    }


def load_observations(path, questions):
    """Import an evaluation JSONL or the stage-3 CLI's JSON report."""
    if path.suffix.lower() != ".json":
        return read_rows(path), {}
    report = json.loads(path.read_text(encoding="utf-8-sig"))
    ids_by_text = {row["question"]: row["question_id"] for row in questions}
    if len(ids_by_text) != len(questions):
        raise ValueError("Stage-3 report import requires unique question texts.")
    observations = []
    for row in report["results"]:
        qid = ids_by_text.get(row["question"])
        if qid is None:
            raise ValueError("Stage-3 report contains a question absent from the evaluation data.")
        observations.append({**row, "question_id": qid})
    return observations, {key: value for key, value in report.items() if key != "results"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True, help="JSONL observations or a stage-3 CLI JSON report.")
    parser.add_argument("--pages", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--snapshot", type=Path, help="Use the stage-3 baseline coordinate adapter.")
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.snapshot) == bool(args.pages and args.corpus) or bool(args.pages) != bool(args.corpus):
        parser.error("Choose --snapshot or both --pages and --corpus.")
    pages, corpus = (baseline_coordinates(args.snapshot) if args.snapshot
                     else (read_rows(args.pages), read_rows(args.corpus)))
    questions = read_rows(args.questions)
    observations, metadata = load_observations(args.run, questions)
    result = evaluate(questions, observations, pages, corpus, args.k)
    files = {"questions": args.questions, "run": args.run}
    if args.snapshot:
        files.update(pages=args.snapshot / "data/output/pages.jsonl",
                     corpus=args.snapshot / "data/output/chunks.jsonl")
    else:
        files.update(pages=args.pages, corpus=args.corpus)
    result["input_sha256"] = {name: sha256(path.read_bytes()).hexdigest() for name, path in files.items()}
    result["run_metadata"] = metadata
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


if __name__ == "__main__":
    main()
