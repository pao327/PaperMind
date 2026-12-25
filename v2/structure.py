"""Page structure helpers. Preserve PDF bytes, page numbers, and extracted originals."""

import re

import pymupdf


SOFT_BREAK = re.compile(r"(?<=[a-z]{3})-\n(?=[a-z]{2})")
NUMERIC_ROW = re.compile(r"^\s*(\S.*?)\s{2,}([0-9][\d.,±%* /−-]+)$")


def readable_text(text):
    # Limit repair to lowercase English continuations. Keep formulas and identifiers literal.
    return SOFT_BREAK.sub("", text)


def rows_from_text(text):
    rows = []
    for line in text.splitlines():
        match = NUMERIC_ROW.match(line)
        if match:
            label, values = match.groups()
            cells = re.split(r"\s{2,}", values.strip())
            if len(cells) >= 2:
                rows.append([label, *cells])
    return rows


def inspect_page(pdf_bytes, page_number):
    """Extract block order, table cells and formula-like lines for one original PDF page."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[page_number - 1]
        blocks = [block for block in page.get_text("blocks") if block[6] == 0]
        mid = page.rect.x0 + page.rect.width / 2
        left = [b for b in blocks if b[2] < mid]
        right = [b for b in blocks if b[0] >= mid]
        if len(left) >= 2 and len(right) >= 2:
            walls = sorted((b for b in blocks if b not in left and b not in right), key=lambda b: b[1])
            ordered = []
            for wall in walls:
                for column in (left, right):
                    before = sorted((b for b in column if b[1] < wall[1]), key=lambda b: b[1])
                    ordered.extend(before)
                    column[:] = [b for b in column if b not in before]
                ordered.append(wall)
            ordered.extend(sorted(left, key=lambda b: b[1]))
            ordered.extend(sorted(right, key=lambda b: b[1]))
        else:
            ordered = sorted(blocks, key=lambda b: (b[1], b[0]))
        raw = page.get_text("text", sort=True)
        tables = [table.extract() for table in page.find_tables(strategy="lines").tables]
        return {
            "page": page_number, "ordered_text": readable_text("\n\n".join(b[4] for b in ordered)),
            "tables": tables, "numeric_rows": rows_from_text(raw),
            "formula_lines": [line.strip() for line in raw.splitlines()
                              if any(mark in line for mark in ("∑", "≈", "∝", "∆", "∈"))],
        }


def evidence_text(text):
    rows = rows_from_text(text)
    result = readable_text(text)
    if rows:
        rendered = "\n".join(" | ".join(row) for row in rows[:8])
        result += "\n\nExtracted numeric rows (original column order):\n" + rendered
    return result
