"""Cosine-similarity search over stored chunk embeddings."""

from __future__ import annotations

import importlib
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from .embed import OllamaClient
from .errors import LocalRagError
from .store import blob_to_vec

SNIPPET_CHARS = 700
ENV_BACKEND = "LOCAL_RAG_BACKEND"


def make_snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    """Collapse whitespace and truncate for plain-text (never HTML) display."""
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: max(0, limit - 3)].rstrip() + "..."


def _load_numpy():
    try:
        return importlib.import_module("numpy")
    except Exception:  # noqa: BLE001 - any import failure means "use fallback"
        return None


def _select_backend(backend: str) -> str:
    choice = (backend or "auto").strip().lower()
    if choice == "auto":
        env_choice = (os.environ.get(ENV_BACKEND) or "").strip().lower()
        if env_choice in ("python", "numpy"):
            choice = env_choice
    if choice not in ("auto", "python", "numpy"):
        choice = "auto"
    if choice == "python":
        return "python"
    np = _load_numpy()
    if np is not None:
        return "numpy"
    if choice == "numpy":
        raise LocalRagError(
            "NumPy backend was requested but numpy is not installed. "
            "Install it with `pip install \"local-rag[speed]\"` or unset {}.".format(ENV_BACKEND)
        )
    return "python"


def _score_numpy(np: Any, query_vec: Sequence[float], rows: Sequence[tuple], backend: str):
    q = np.asarray(list(query_vec), dtype=np.float32).reshape(-1)
    dim = int(q.size)
    qn = float(np.linalg.norm(q)) or 1.0
    valid: List[Tuple[int, Any]] = []
    if dim > 0:
        for index, row in enumerate(rows):
            if len(row[5]) % 4 != 0:
                continue
            vec = np.frombuffer(row[5], dtype=np.float32)
            if vec.size == dim:
                valid.append((index, vec))
    scored: List[Tuple[float, int]] = []
    if valid:
        matrix = np.empty((len(valid), dim), dtype=np.float32)
        for position, (_, vec) in enumerate(valid):
            matrix[position] = vec
        norms = np.linalg.norm(matrix, axis=1)
        norms[norms == 0] = 1.0
        sims = (matrix @ q) / (norms * qn)
        for position, (row_index, _) in enumerate(valid):
            scored.append((float(sims[position]), row_index))
    return _build_results(rows, scored, backend)


def _score_python(query_vec: Sequence[float], rows: Sequence[tuple], backend: str):
    q = [float(value) for value in query_vec]
    dim = len(q)
    qn = math.sqrt(math.fsum(value * value for value in q)) or 1.0
    scored: List[Tuple[float, int]] = []
    if dim > 0:
        for index, row in enumerate(rows):
            blob = row[5]
            if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) % 4 != 0:
                continue
            vec = blob_to_vec(bytes(blob))
            if len(vec) != dim:
                continue
            dot = math.fsum(a * b for a, b in zip(vec, q))
            norm = math.sqrt(math.fsum(a * a for a in vec)) or 1.0
            scored.append((dot / (norm * qn), index))
    return _build_results(rows, scored, backend)


def _build_results(
    rows: Sequence[tuple], scored: Sequence[Tuple[float, int]], backend: str
) -> Tuple[List[Dict[str, Any]], str]:
    ordered = sorted(
        scored,
        key=lambda item: (
            -item[0],
            rows[item[1]][0],
            rows[item[1]][1],
            rows[item[1]][2],
        ),
    )
    results: List[Dict[str, Any]] = []
    for score, index in ordered:
        row = rows[index]
        results.append(
            {
                "score": round(float(score), 4),
                "path": row[0],
                "start_line": row[1],
                "end_line": row[2],
                "heading": row[3],
                "snippet": make_snippet(row[4]),
            }
        )
    return results, backend


def rank(
    query_vec: Sequence[float],
    rows: Sequence[tuple],
    k: int = 8,
    backend: str = "auto",
) -> Tuple[List[Dict[str, Any]], str]:
    """Rank rows by cosine similarity to *query_vec*.

    *rows* are tuples of (path, start_line, end_line, heading, text,
    embedding_blob). Returns (results, backend_used). The NumPy fast path is
    used when available; otherwise a pure-Python implementation is used.
    """
    chosen = _select_backend(backend)
    if chosen == "numpy":
        np = _load_numpy()
        if np is None:
            raise LocalRagError("NumPy backend is not available.")
        ordered, used = _score_numpy(np, query_vec, rows, "numpy")
    else:
        ordered, used = _score_python(query_vec, rows, "python")
    if len(ordered) > max(1, k):
        ordered = ordered[: max(1, k)]
    return ordered, used


def search_index(
    db_path: Path,
    query: str,
    client: OllamaClient,
    k: int = 8,
    backend: str = "auto",
) -> Tuple[List[Dict[str, Any]], str]:
    """Embed *query* and return the top-k matching chunks from *db_path*."""
    path = Path(db_path)
    if not path.exists():
        raise LocalRagError("Index not found at {}. Run `local-rag index` first.".format(path))
    if path.is_dir():
        raise LocalRagError("Database path is a directory, not a file: {}".format(path))
    try:
        con = sqlite3.connect(str(path))
        try:
            has_chunks = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks'"
            ).fetchone()
            rows: List[tuple] = []
            if has_chunks:
                rows = con.execute(
                    "SELECT path, start_line, end_line, heading, text, embedding "
                    "FROM chunks ORDER BY id"
                ).fetchall()
        finally:
            con.close()
    except sqlite3.Error as exc:
        raise LocalRagError("Cannot read database {}: {}".format(path, exc)) from exc

    if not rows:
        raise LocalRagError("Index is empty ({}). Run `local-rag index` first.".format(path))

    query_vector = client.embed([query])[0]
    return rank(query_vector, rows, k=k, backend=backend)
