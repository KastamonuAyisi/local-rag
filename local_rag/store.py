"""SQLite index storage, file discovery and incremental indexing."""

from __future__ import annotations

import array
import hashlib
import os
import re
import sqlite3
import stat
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .chunker import (
    Chunk,
    chunk_text,
    decode_bytes,
    embedding_text,
    is_binary_bytes,
)
from .embed import OllamaClient
from .errors import LocalRagError, OllamaError

MAX_FILE_BYTES = 500_000
BATCH = 24
EXTENSIONS = frozenset({".md", ".markdown", ".txt"})
SKIP_DIRS = frozenset(
    {".git", "node_modules", "__pycache__", ".venv", "dist", "build"}
)
SKIP_NAME_RE = re.compile(r"sync-conflict", re.IGNORECASE)

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS files("
    "path TEXT PRIMARY KEY, mtime REAL, size INTEGER, sha TEXT)",
    "CREATE TABLE IF NOT EXISTS chunks("
    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
    "path TEXT, start_line INTEGER, end_line INTEGER, "
    "heading TEXT, text TEXT, embedding BLOB, dim INTEGER)",
    "CREATE INDEX IF NOT EXISTS idx_chunks_path ON chunks(path)",
)

INSERT_CHUNK = (
    "INSERT INTO chunks(path, start_line, end_line, heading, text, embedding, dim) "
    "VALUES(?,?,?,?,?,?,?)"
)
UPSERT_FILE = "INSERT OR REPLACE INTO files(path, mtime, size, sha) VALUES(?,?,?,?)"


def vec_to_blob(vector: Sequence[float]) -> bytes:
    """Pack a vector as native float32 bytes."""
    return array.array("f", vector).tobytes()


def blob_to_vec(blob: bytes) -> array.array:
    """Unpack float32 bytes into an array('f')."""
    values = array.array("f")
    values.frombytes(blob)
    return values


def is_link_like(path: str) -> bool:
    """True for symlinks (and Windows junctions where supported)."""
    try:
        if os.path.islink(path):
            return True
    except OSError:
        return True
    isjunction = getattr(os.path, "isjunction", None)
    if isjunction is not None:
        try:
            if isjunction(path):
                return True
        except OSError:
            return True
    return False


def connect_db(db_path: Path) -> sqlite3.Connection:
    """Open (and create parent directories for) the SQLite index."""
    db_text = str(db_path)
    try:
        if db_path.exists() and db_path.is_dir():
            raise LocalRagError("Database path is a directory, not a file: {}".format(db_text))
        db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if os.name == "posix":
            # SQLite normally creates an index using 0666 masked by umask.
            # The index contains the original note text, so reserve a new
            # file with owner-only permissions before SQLite opens it.
            # O_EXCL preserves existing files and is safe for concurrent
            # first-time indexers without changing the process-wide umask.
            try:
                fd = os.open(db_text, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                # A dangling link is not an existing database: allowing SQLite
                # to follow it would create its target with default permissions.
                if db_path.is_symlink() and not db_path.exists():
                    raise LocalRagError(
                        "Database path is a dangling symlink: {}".format(db_text)
                    )
            else:
                os.close(fd)
        return sqlite3.connect(db_text)
    except sqlite3.Error as exc:
        raise LocalRagError("Cannot open database {}: {}".format(db_text, exc)) from exc
    except OSError as exc:
        raise LocalRagError("Cannot prepare database path {}: {}".format(db_text, exc)) from exc


def init_db(con: sqlite3.Connection) -> None:
    for statement in SCHEMA:
        con.execute(statement)
    con.commit()


def _on_walk_error(exc: OSError) -> None:
    # An incomplete directory traversal is not evidence of file deletion.
    # Discovery runs before SQLite is opened, so abort the entire update.
    raise LocalRagError(
        "Directory traversal failed; index not updated. Previously cached "
        "results may remain searchable: {}".format(exc.filename or "unknown directory")
    ) from exc


def _walk_root(root: str) -> List[str]:
    """Yield candidate file paths below *root* without following symlinked dirs."""
    found: List[str] = []
    for dirpath, dirnames, filenames in os.walk(
        root, topdown=True, followlinks=False, onerror=_on_walk_error
    ):
        kept_dirs = []
        for name in sorted(dirnames):
            if name.lower() in SKIP_DIRS:
                continue
            full = os.path.join(dirpath, name)
            if is_link_like(full):
                continue
            kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            found.append(os.path.join(dirpath, name))
    return found


def collect_files(roots: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Discover indexable files under *roots*.

    Returns (files, missing_roots). Files are absolute paths, sorted and
    de-duplicated by real path. Symlinks (files and directories) are skipped,
    including explicit linked roots, which count as unavailable.
    """
    files: List[str] = []
    missing: List[str] = []
    seen_real = set()

    for root in roots:
        root_path = os.path.abspath(os.path.expanduser(root))
        # os.walk(..., followlinks=False) only skips linked descendants;
        # it still traverses a symbolic link supplied as its starting root.
        # Treat a linked root like any other unscanned/unavailable root.
        if is_link_like(root_path):
            missing.append(root_path)
            continue
        if os.path.isfile(root_path):
            candidates = [root_path]
        elif os.path.isdir(root_path):
            candidates = _walk_root(root_path)
        else:
            missing.append(root_path)
            continue

        for path in candidates:
            try:
                if is_link_like(path):
                    continue
                name = os.path.basename(path)
                if SKIP_NAME_RE.search(name):
                    continue
                if os.path.splitext(name)[1].lower() not in EXTENSIONS:
                    continue
                info = os.stat(path)
                if not stat.S_ISREG(info.st_mode):
                    continue
                if info.st_size > MAX_FILE_BYTES:
                    continue
                real = os.path.normcase(os.path.realpath(path))
                if real in seen_real:
                    continue
                seen_real.add(real)
                files.append(path)
            except OSError:
                continue

    files.sort()
    return files, missing


def _path_in_root(path: str, root: str) -> bool:
    """Match a cached absolute path to a root, including a single-file root."""
    # Compare complete path components rather than a string prefix (e.g.
    # /notes and /notes-old are different roots), including Windows casing.
    path = os.path.normcase(path)
    root = os.path.normcase(root)
    try:
        return os.path.commonpath((path, root)) == root
    except ValueError:
        # Windows paths on different drives cannot share a root.
        return False


def _file_embedding_inputs(chunks: Sequence[Chunk]) -> List[str]:
    return [embedding_text(chunk.heading, chunk.text) for chunk in chunks]


def index_files(
    db_path: Path,
    client: OllamaClient,
    roots: Sequence[str],
    force: bool = False,
    log: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Incrementally index *roots* into the SQLite database at *db_path*.

    Returns a summary dict. Raises OllamaError when the embedding server fails
    (already committed files stay committed) and LocalRagError for fatal setup
    problems. Per-file read/parse failures are counted under ``errors`` and do
    not abort the run.
    """
    def emit(message: str) -> None:
        if log is not None:
            log(message)

    files, missing = collect_files(roots)
    if missing and len(missing) == len(roots):
        raise LocalRagError(
            "None of the configured roots exist as supported non-link files/directories: {}".format(
                ", ".join(missing)
            )
        )

    summary: Dict[str, Any] = {
        "files_found": len(files),
        "indexed": 0,
        "unchanged": 0,
        "skipped": 0,
        "removed": 0,
        "errors": 0,
        "chunks_written": 0,
        "missing_roots": list(missing),
        "messages": [
            "Root does not exist or is a link/unsupported path, skipping: {}".format(item)
            for item in missing
        ],
    }

    con = connect_db(db_path)
    try:
        init_db(con)
        known = {
            row[0]: (row[1], row[2])
            for row in con.execute("SELECT path, mtime, size FROM files")
        }
        seen = set()
        changed: List[Tuple[str, os.stat_result]] = []
        for path in files:
            seen.add(path)
            try:
                info = os.stat(path)
            except OSError as exc:
                summary["errors"] += 1
                summary["messages"].append("Cannot stat {}: {}".format(path, exc))
                continue
            if (
                not force
                and path in known
                and known[path][0] == info.st_mtime
                and known[path][1] == info.st_size
            ):
                summary["unchanged"] += 1
                continue
            changed.append((path, info))

        # Files from an unavailable configured root have not been scanned.
        # Absence from this run's candidates is not evidence of their deletion.
        removed = []
        retained = 0
        for key in known:
            if key in seen:
                continue
            if any(_path_in_root(key, root) for root in missing):
                retained += 1
            else:
                removed.append(key)
        if retained:
            summary["messages"].append(
                "Retained {} cached file(s) in unavailable roots; "
                "search results may be stale until those roots are accessible.".format(retained)
            )
        if removed:
            try:
                con.executemany("DELETE FROM chunks WHERE path=?", [(key,) for key in removed])
                con.executemany("DELETE FROM files WHERE path=?", [(key,) for key in removed])
                con.commit()
            except sqlite3.Error as exc:
                con.rollback()
                raise LocalRagError("Database error while removing deleted files: {}".format(exc)) from exc
            summary["removed"] = len(removed)
            emit("Removed {} deleted file(s) from the index".format(len(removed)))

        emit("{} file(s) to process ({} unchanged)".format(len(changed), summary["unchanged"]))

        for position, (path, info) in enumerate(changed, 1):
            try:
                with open(path, "rb") as handle:
                    data = handle.read(MAX_FILE_BYTES + 1)
                if len(data) > MAX_FILE_BYTES or is_binary_bytes(data):
                    con.execute("DELETE FROM chunks WHERE path=?", (path,))
                    con.execute("DELETE FROM files WHERE path=?", (path,))
                    con.commit()
                    summary["skipped"] += 1
                    emit("Skipped binary or oversized file: {}".format(path))
                    continue

                chunks = chunk_text(decode_bytes(data))
                digest = hashlib.sha1(data).hexdigest()

                if not chunks:
                    con.execute("DELETE FROM chunks WHERE path=?", (path,))
                    con.execute(UPSERT_FILE, (path, info.st_mtime, info.st_size, digest))
                    con.commit()
                    summary["indexed"] += 1
                    emit("[{}/{}] {} (no indexable text)".format(position, len(changed), path))
                    continue

                texts = _file_embedding_inputs(chunks)
                embeddings: List[List[float]] = []
                for start in range(0, len(texts), BATCH):
                    batch = texts[start : start + BATCH]
                    vectors = client.embed(batch)
                    if len(vectors) != len(batch):
                        raise OllamaError(
                            "Ollama returned {} embedding(s) for a batch of {}.".format(
                                len(vectors), len(batch)
                            )
                        )
                    embeddings.extend(vectors)
                if len(embeddings) != len(chunks):
                    raise OllamaError(
                        "Ollama returned {} embedding(s) for {} chunk(s) in {}.".format(
                            len(embeddings), len(chunks), path
                        )
                    )

                rows = [
                    (
                        path,
                        chunk.start_line,
                        chunk.end_line,
                        chunk.heading,
                        chunk.text,
                        vec_to_blob(vector),
                        len(vector),
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]
                con.execute("DELETE FROM chunks WHERE path=?", (path,))
                con.executemany(INSERT_CHUNK, rows)
                con.execute(UPSERT_FILE, (path, info.st_mtime, info.st_size, digest))
                con.commit()
                summary["indexed"] += 1
                summary["chunks_written"] += len(chunks)
                emit(
                    "[{}/{}] {} ({} chunk(s))".format(
                        position, len(changed), path, len(chunks)
                    )
                )
            except OllamaError:
                # Keep the old version of this file and stop: the server is down
                # or misconfigured, so every further file would fail the same way.
                con.rollback()
                raise
            except sqlite3.Error as exc:
                con.rollback()
                raise LocalRagError("Database error while indexing {}: {}".format(path, exc)) from exc
            except Exception as exc:  # noqa: BLE001 - one bad file must not abort the run
                con.rollback()
                summary["errors"] += 1
                summary["messages"].append("Error indexing {}: {}".format(path, exc))
    finally:
        con.close()

    return summary


def _table_names(con: sqlite3.Connection) -> set:
    try:
        return {
            row[0]
            for row in con.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
    except sqlite3.Error as exc:
        raise LocalRagError("Cannot read database: {}".format(exc)) from exc


def get_stats(db_path: Path) -> Dict[str, Any]:
    """Return file/chunk counts and database size. Never creates the database."""
    path = Path(db_path)
    files = 0
    chunks = 0
    db_bytes = 0
    if path.exists():
        if path.is_dir():
            raise LocalRagError("Database path is a directory, not a file: {}".format(path))
        try:
            db_bytes = path.stat().st_size
            con = sqlite3.connect(str(path))
            try:
                tables = _table_names(con)
                if "files" in tables:
                    files = int(con.execute("SELECT COUNT(*) FROM files").fetchone()[0])
                if "chunks" in tables:
                    chunks = int(con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
            finally:
                con.close()
        except sqlite3.Error as exc:
            raise LocalRagError("Cannot read database {}: {}".format(path, exc)) from exc
        except OSError as exc:
            raise LocalRagError("Cannot read database {}: {}".format(path, exc)) from exc
    return {
        "path": str(path),
        "files": files,
        "chunks": chunks,
        "db_bytes": int(db_bytes),
    }
