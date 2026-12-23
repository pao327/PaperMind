"""Extract page text and retain its provenance through token windowing."""

from bisect import bisect_left, bisect_right
from hashlib import sha256
from pathlib import Path
import json
from tempfile import NamedTemporaryFile

PAGE_SEPARATOR = "\n\n"


def extract_pages(pdf_path: Path, source: str) -> list[dict]:
    import pymupdf

    pdf_bytes = pdf_path.read_bytes()
    document_id = sha256(pdf_bytes).hexdigest()
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
        return [
            {
                "document_id": document_id,
                "source": source,
                "filename": pdf_path.name,
                "page": page.number + 1,
                "text": page.get_text("text", sort=True),
            }
            for page in document
        ]


def chunk_pages(pages, encoding, size=512, overlap=64):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size.")

    # Retain empty pages in pages.jsonl. They contribute no text to the stream.
    nonempty = [page for page in pages if page["text"]]
    if not nonempty:
        return []

    text = PAGE_SEPARATOR.join(page["text"] for page in nonempty)
    raw = text.encode("utf-8")
    page_starts = [0]
    for page in nonempty[:-1]:
        page_starts.append(
            page_starts[-1] + len(page["text"].encode("utf-8")) + len(PAGE_SEPARATOR)
        )

    tokens = encoding.encode_ordinary(text)
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(encoding.decode_single_token_bytes(token)))

    # Tokens can split a Unicode character. Cut only at valid UTF-8 boundaries.
    boundaries = [
        index for index, offset in enumerate(offsets)
        if offset == len(raw) or raw[offset] & 0xC0 != 0x80
    ]

    chunks = []
    start = 0
    while start < len(tokens):
        end_slot = bisect_right(boundaries, start + size) - 1
        while boundaries[end_slot] > start:
            end = boundaries[end_slot]
            left, right = offsets[start], offsets[end]
            content = raw[left:right].decode("utf-8")
            count = len(encoding.encode_ordinary(content))
            if count <= size:
                break
            end_slot -= 1
        else:
            raise ValueError("Chunk size is too small for a Unicode character.")

        first_page = nonempty[bisect_right(page_starts, left) - 1]
        last_page = nonempty[bisect_left(page_starts, right) - 1]
        document_id = first_page["document_id"]
        identity = f"{document_id}:{encoding.name}:{size}:{overlap}:{start}:{end}"
        chunks.append({
            "chunk_id": sha256(identity.encode("utf-8")).hexdigest(),
            "document_id": document_id,
            "source": first_page["source"],
            "text": content,
            "page_start": first_page["page"],
            "page_end": last_page["page"],
            "token_count": count,
            "token_start": start,
            "token_end": end,
            "byte_start": left,
            "byte_end": right,
        })

        if end == len(tokens):
            break
        # When a target start splits a character, advance to the next valid
        # boundary. This may reduce overlap and always preserves coverage.
        next_slot = bisect_left(boundaries, max(start + 1, end - overlap))
        start = boundaries[next_slot]

    return chunks


def write_jsonl(path: Path, records) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.close()
            temporary.replace(path)
        finally:
            handle.close()
            temporary.unlink(missing_ok=True)
