"""Line-based, heading-aware chunking for Markdown and plain text."""

from __future__ import annotations

import re
from typing import List, NamedTuple

CHUNK_CHARS = 1400
OVERLAP_CHARS = 200
EMBED_TEXT_MAX_CHARS = 2200
HEADING_MAX_CHARS = 120
MIN_CHUNK_CHARS = 20

# ATX-style Markdown headings ("# Title" through "###### Title").
HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$")
BINARY_SNIFF_BYTES = 8192


class Chunk(NamedTuple):
    start_line: int
    end_line: int
    heading: str
    text: str


def is_binary_bytes(data: bytes) -> bool:
    """Heuristic binary sniff: NUL bytes or many control characters."""
    sample = data[:BINARY_SNIFF_BYTES]
    if not sample:
        return False
    if b"\x00" in sample:
        return True
    allowed = {9, 10, 12, 13, 27}  # tab, LF, FF, CR, ESC
    control = sum(1 for b in sample if (b < 32 and b not in allowed) or b == 127)
    return control / len(sample) > 0.30


def decode_bytes(data: bytes) -> str:
    """Decode file bytes as UTF-8 (BOM stripped, undecodable bytes replaced)."""
    return data.decode("utf-8-sig", errors="replace")


def heading_of(line: str) -> str:
    """Return the heading text if *line* is an ATX Markdown heading, else ''."""
    match = HEADING_RE.match(line.strip())
    if not match:
        return ""
    return match.group(1).strip()[:HEADING_MAX_CHARS]


def embedding_text(heading: str, text: str) -> str:
    """Build the string that is sent to the embedding model for a chunk."""
    prefix = (heading + "\n") if heading else ""
    return (prefix + text)[:EMBED_TEXT_MAX_CHARS]


def chunk_text(
    text: str,
    chunk_chars: int = CHUNK_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> List[Chunk]:
    """Split *text* into line-based chunks of roughly *chunk_chars* characters.

    - Chunks carry the most recent ATX Markdown heading.
    - Consecutive chunks overlap by up to *overlap_chars* characters (whole
      trailing lines are carried over).
    - Very long single lines are split into fixed-size pieces.
    - Line numbers are 1-based and refer to the original text.
    """
    lines = text.splitlines()
    chunks: List[Chunk] = []
    buf: List[tuple] = []  # (line_number, line)
    buf_len = 0
    heading = ""
    last_heading = ""
    has_new = False

    def flush_buffer() -> None:
        nonlocal buf, buf_len, has_new
        if buf and has_new:
            chunks.append(
                Chunk(buf[0][0], buf[-1][0], heading, "\n".join(line for _, line in buf))
            )
        keep: List[tuple] = []
        klen = 0
        for item in reversed(buf):
            if klen + len(item[1]) > overlap_chars:
                break
            keep.insert(0, item)
            klen += len(item[1]) + 1
        buf = keep
        buf_len = klen
        has_new = False

    for idx, line in enumerate(lines, 1):
        found = heading_of(line)
        if found:
            last_heading = found
        if not has_new:
            heading = last_heading

        if len(line) > chunk_chars * 2:
            # Flush whatever real content precedes this very long line.
            if buf and has_new:
                chunks.append(
                    Chunk(buf[0][0], buf[-1][0], heading, "\n".join(l for _, l in buf))
                )
            buf, buf_len, has_new = [], 0, False
            for pos in range(0, len(line), chunk_chars):
                part = line[pos : pos + chunk_chars]
                if part.strip():
                    chunks.append(Chunk(idx, idx, heading, part))
            continue

        buf.append((idx, line))
        buf_len += len(line) + 1
        has_new = True
        if buf_len >= chunk_chars:
            flush_buffer()

    if buf and has_new and any(line.strip() for _, line in buf):
        chunks.append(
            Chunk(buf[0][0], buf[-1][0], heading, "\n".join(line for _, line in buf))
        )

    result: List[Chunk] = []
    for chunk in chunks:
        cleaned = chunk.text.strip()
        if not cleaned:
            continue
        if len(cleaned) < MIN_CHUNK_CHARS and len(chunks) > 1:
            continue
        result.append(Chunk(chunk.start_line, chunk.end_line, chunk.heading, cleaned))
    return result
