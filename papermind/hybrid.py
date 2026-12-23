"""Lexical BM25 and reciprocal rank fusion over existing chunk metadata."""

from collections import Counter, defaultdict
import math
import re
import unicodedata


HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af"
TOKEN = re.compile(rf"[{HAN}]+|[a-z]+|[0-9]+(?:,[0-9]{{3}})*(?:\.[0-9]+)?")


def lexical_tokens(text):
    text = unicodedata.normalize("NFKD", text.casefold())
    text = "".join(char for char in text if not unicodedata.combining(char))
    tokens = []
    for match in TOKEN.finditer(text):
        term = match.group()
        if re.match(rf"[{HAN}]", term):
            tokens.extend(term)
            tokens.extend(term[i:i+2] for i in range(len(term) - 1))
        else:
            tokens.append(term.replace(",", ""))
    return tokens


class BM25:
    """In-memory inverted index with positive IDF and stable FAISS-position ties."""

    def __init__(self, mapping, *, k1=1.2, b=0.75):
        self.mapping = list(mapping)
        if not self.mapping or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 needs a nonempty corpus and valid k1 and b.")
        documents = [Counter(lexical_tokens(row["chunk"]["text"])) for row in self.mapping]
        lengths = [sum(counts.values()) for counts in documents]
        avg_length = sum(lengths) / len(lengths) or 1
        frequencies = Counter(term for counts in documents for term in counts)
        self.postings = defaultdict(list)
        for position, (counts, length) in enumerate(zip(documents, lengths, strict=True)):
            norm = k1 * (1 - b + b * length / avg_length)
            for term, count in counts.items():
                df = frequencies[term]
                idf = math.log1p((len(documents) - df + 0.5) / (df + 0.5))
                weight = idf * count * (k1 + 1) / (count + norm)
                self.postings[term].append((position, weight))

    def search(self, question, top_k=20):
        if top_k < 1:
            raise ValueError("top_k must be positive.")
        scores = defaultdict(float)
        for term in dict.fromkeys(lexical_tokens(question)):
            for position, weight in self.postings.get(term, ()):
                scores[position] += weight
        positions = sorted(scores, key=lambda pos: (-scores[pos], pos))
        return [{**self.mapping[pos], "score": scores[pos]} for pos in positions[:top_k]]


def reciprocal_rank_fusion(rankings, top_k=5, smoothing=60):
    if top_k < 1 or smoothing < 0:
        raise ValueError("Provide a positive top_k and nonnegative smoothing.")
    totals = defaultdict(float)
    first = {}
    origin = {}
    for ranking in rankings:
        seen = set()
        for rank, hit in enumerate(ranking, 1):
            chunk_id = hit["chunk"]["chunk_id"]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            totals[chunk_id] += 1 / (smoothing + rank)
            first[chunk_id] = min(first.get(chunk_id, rank), rank)
            origin[chunk_id] = hit
    ordered = sorted(totals, key=lambda cid: (-totals[cid], first[cid], origin[cid]["index_position"], cid))
    return [{**origin[cid], "score": totals[cid]} for cid in ordered[:top_k]]
