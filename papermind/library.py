"""Transactional storage and scoped retrieval for a local PDF library."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import faiss
import numpy as np
import tiktoken

from .embedding import DIMENSION, MODEL_REVISION
from .hybrid import BM25, reciprocal_rank_fusion
from .pipeline import PAGE_SEPARATOR, chunk_pages, extract_pages
from .rag import retrieve
from .vector_index import build_index


SCHEMA = """
CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS papers (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL,
    filename TEXT NOT NULL, pdf BLOB NOT NULL, pages TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, paper_id TEXT NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL, payload TEXT NOT NULL, vector BLOB NOT NULL,
    UNIQUE(paper_id, ordinal)
);
CREATE TABLE IF NOT EXISTS indexes (
    id INTEGER PRIMARY KEY CHECK(id=1), identity TEXT NOT NULL,
    dense BLOB NOT NULL, lexical TEXT NOT NULL
);
"""
PROFILE = {"embedding_revision": MODEL_REVISION, "vector_dimension": DIMENSION,
           "tokenizer": "cl100k_base", "chunk_size": 512, "overlap": 64,
           "dense": "IndexFlatIP", "bm25_k1": 1.2, "bm25_b": 0.75}


def dump(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def build_bm25(mapping):
    return BM25(mapping, k1=PROFILE["bm25_k1"], b=PROFILE["bm25_b"]) if mapping else None


def fingerprint(mapping, vectors, dense, lexical):
    digest = sha256()
    digest.update(dump(mapping).encode("utf-8"))
    digest.update(vectors.tobytes())
    digest.update(dense)
    digest.update(lexical.encode("utf-8"))
    return digest.hexdigest()


class Library:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as db, db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and not db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table'"
            ).fetchone():
                db.executescript("BEGIN IMMEDIATE;\n" + SCHEMA)
                db.execute("INSERT OR IGNORE INTO settings VALUES ('profile', ?)", (dump(PROFILE),))
                db.execute("PRAGMA user_version=1")
            elif version != 1:
                raise ValueError("Unsupported PaperMind library format.")
            profile = db.execute("SELECT value FROM settings WHERE key='profile'").fetchone()
            if not profile or json.loads(profile[0]) != PROFILE:
                raise ValueError("Library indexing profile differs from the current code.")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("PRAGMA foreign_keys=ON")
        return db

    def list_papers(self):
        with closing(self.connect()) as db:
            rows = db.execute("""
                SELECT p.id, p.title, p.source, p.filename, p.pages, count(c.id)
                FROM papers p LEFT JOIN chunks c ON c.paper_id=p.id
                GROUP BY p.id ORDER BY p.title, p.id
            """)
            return [
                {"document_id": cid, "title": title, "source": source, "filename": filename,
                 "pages": len(json.loads(pages)), "chunks": count}
                for cid, title, source, filename, pages, count in rows
            ]

    def original_pdf(self, document_id):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT filename, pdf FROM papers WHERE id=?", (document_id,)
            ).fetchone()
            if row is None:
                raise ValueError("The selected paper is no longer in the library.")
            return row

    def contains(self, document_id):
        with closing(self.connect()) as db:
            return db.execute("SELECT 1 FROM papers WHERE id=?", (document_id,)).fetchone() is not None

    @staticmethod
    def resolve(db, prefix):
        rows = db.execute("SELECT id FROM papers WHERE substr(id,1,?)=?",
                          (len(prefix), prefix)).fetchall()
        if len(rows) != 1:
            raise ValueError(f"Unknown or ambiguous paper ID: {prefix}")
        return rows[0][0]

    def import_pdf(self, pdf_path, encoder, *, title=None, source=None, progress=None):
        path = Path(pdf_path)
        original = path.read_bytes()
        document_id = sha256(original).hexdigest()
        if self.contains(document_id):
            return {"status": "duplicate", "document_id": document_id}

        source = source or path.resolve().as_uri()
        title = title or path.stem
        if progress:
            progress(20, '提取 PDF 页文本')
        pages = extract_pages(path, source)
        if not pages or any(page["document_id"] != document_id for page in pages):
            raise ValueError("PDF is empty or changed while being read.")
        if not any(page["text"].strip() for page in pages):
            raise ValueError("PDF has no extractable text. OCR is not part of this importer.")
        if progress:
            progress(40, '生成带页码的 Chunk')
        encoding = tiktoken.get_encoding(PROFILE["tokenizer"])
        chunks = chunk_pages(pages, encoding, PROFILE["chunk_size"], PROFILE["overlap"])
        if progress:
            progress(60, '计算 Embedding')
        ids = encoder.tokenize([chunk["text"] for chunk in chunks])
        vectors = np.ascontiguousarray(encoder.encode(ids, batch_size=8), dtype="<f4")
        if (vectors.shape != (len(chunks), DIMENSION)
                or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-6, rtol=0)):
            raise ValueError("Embedding output has invalid dimensions or norms.")
        if progress:
            progress(85, '更新 FAISS 和 BM25 索引')
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM papers WHERE id=?", (document_id,)).fetchone():
                return {"status": "duplicate", "document_id": document_id}
            db.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?)",
                       (document_id, title, source, path.name, original, dump(pages)))
            db.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?)", (
                (chunk["chunk_id"], document_id, i, dump(chunk), vector.tobytes())
                for i, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True))
            ))
            self.rebuild(db)
        return {"status": "imported", "document_id": document_id, "title": title,
                "pages": len(pages), "chunks": len(chunks)}

    def delete(self, paper_id):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            document_id = self.resolve(db, paper_id)
            db.execute("DELETE FROM papers WHERE id=?", (document_id,))
            self.rebuild(db)
        return document_id

    @staticmethod
    def rows(db, document_id=None):
        sql = """
            SELECT c.id, c.paper_id, c.payload, c.vector, p.title
            FROM chunks c JOIN papers p ON p.id=c.paper_id
        """
        params = ()
        if document_id is not None:
            sql += " WHERE c.paper_id=?"
            params = (document_id,)
        mapping, serialized = [], []
        for chunk_id, paper_id, text, vector, title in db.execute(
            sql + " ORDER BY c.paper_id, c.ordinal", params
        ):
            chunk = json.loads(text)
            if chunk["chunk_id"] != chunk_id or chunk["document_id"] != paper_id:
                raise ValueError("Stored chunk identity differs from its metadata.")
            mapping.append({"index_position": len(mapping), "chunk": {**chunk, "title": title}})
            serialized.append(vector)
        vectors = np.frombuffer(b"".join(serialized), dtype="<f4").reshape(len(mapping), DIMENSION)
        return mapping, vectors

    def rebuild(self, db):
        mapping, vectors = self.rows(db)
        index = build_index(vectors)
        bm25 = build_bm25(mapping)
        lexical = dump(bm25.postings if bm25 else {})
        dense = faiss.serialize_index(index).tobytes()
        db.execute("INSERT OR REPLACE INTO indexes VALUES (1, ?, ?, ?)",
                   (fingerprint(mapping, vectors, dense, lexical), dense, lexical))

    def load(self, paper_id=None):
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            mapping, vectors = self.rows(db)
            stored = db.execute("SELECT identity,dense,lexical FROM indexes WHERE id=1").fetchone()
            if stored:
                identity, dense, lexical = stored
                if fingerprint(mapping, vectors, dense, lexical) != identity:
                    raise ValueError("Library records and indexes fail digest verification.")
                index = faiss.deserialize_index(np.frombuffer(dense, dtype=np.uint8).copy())
                if (not isinstance(index, faiss.IndexFlatIP) or index.d != DIMENSION
                        or index.ntotal != len(mapping)
                        or (mapping and not np.array_equal(index.reconstruct_n(0, index.ntotal), vectors))):
                    raise ValueError("Stored FAISS rows differ from library records.")
                bm25 = PersistedBM25(mapping, json.loads(lexical)) if mapping else None
            elif mapping:
                raise ValueError("Nonempty library has no index snapshot.")
            else:
                index, bm25 = build_index(vectors), None
            if paper_id is not None:
                mapping, vectors = self.rows(db, self.resolve(db, paper_id))
                index, bm25 = build_index(vectors), build_bm25(mapping)
        return index, mapping, bm25

    def verify(self):
        index, mapping, bm25 = self.load()
        if bm25 and bm25.postings != json.loads(dump(build_bm25(mapping).postings)):
            raise ValueError("Stored BM25 postings differ from the chunk text.")
        with closing(self.connect()) as db, db:
            db.execute("BEGIN")
            papers = db.execute("SELECT id,pdf,pages,source FROM papers").fetchall()
            current, _ = self.rows(db)
            if current != mapping:
                raise ValueError("Library changed during verification. Repeat verify.")
            by_id = {}
            for doc_id, pdf, page_json, source in papers:
                pages = json.loads(page_json)
                if (sha256(pdf).hexdigest() != doc_id
                        or any(p["document_id"] != doc_id or p["source"] != source
                               or p["page"] != number for number, p in enumerate(pages, 1))):
                    raise ValueError("Stored PDF and page metadata differ.")
                text = PAGE_SEPARATOR.join(page["text"] for page in pages if page["text"])
                by_id[doc_id] = (source, text.encode("utf-8"))
            for item in mapping:
                chunk = item["chunk"]
                source, original = by_id[chunk["document_id"]]
                if (source != chunk["source"] or original[chunk["byte_start"]:chunk["byte_end"]]
                        != chunk["text"].encode("utf-8")):
                    raise ValueError("Stored chunk differs from the extracted original.")
            violations = db.execute("PRAGMA foreign_key_check").fetchall()
            integrity = db.execute("PRAGMA quick_check").fetchone()[0]
            if violations or integrity != "ok":
                raise ValueError("SQLite integrity check failed.")
        return {"status": "ok", "papers": len(papers), "chunks": len(mapping), "faiss_rows": index.ntotal,
                "bm25_terms": len(bm25.postings) if bm25 else 0}


class PersistedBM25(BM25):
    def __init__(self, mapping, postings):
        self.mapping = mapping
        self.postings = postings


def hybrid_search(question, encoder, reranker, loaded, top_k=5):
    if not question.strip() or not 1 <= top_k <= 20:
        raise ValueError("Provide a question and a top_k between 1 and 20.")
    index, mapping, bm25 = loaded
    if not mapping:
        return []
    dense = retrieve(question, encoder, index, mapping, 20)
    lexical = bm25.search(question, 20)
    fused = reciprocal_rank_fusion((dense, lexical), 20, 60)
    return reranker.rerank(question, fused, top_k) if reranker is not None else fused[:top_k]
