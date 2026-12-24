"""Command-line interface for local-rag."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, List, Optional, Sequence

from . import __version__
from .config import (
    DEFAULT_MODEL,
    DEFAULT_OLLAMA,
    config_file_path,
    load_config_file,
    resolve_roots,
    resolve_settings,
)
from .embed import OllamaClient
from .errors import LocalRagError
from .search import ENV_BACKEND, _load_numpy, search_index
from .store import get_stats, index_files

EPILOG = """\
examples:
  local-rag index --root ~/notes
  local-rag search "how does incremental indexing work" -k 5
  local-rag search "deploy checklist" --json
  local-rag stats --db ./index.sqlite
  local-rag doctor

environment:
  LOCAL_RAG_ROOTS    {sep}-separated list of roots (used when --root is absent)
  LOCAL_RAG_DB       default database path (overridden by --db)
  OLLAMA_URL         Ollama base URL (default {ollama})
  RAG_EMBED_MODEL    embedding model (default {model})
  LOCAL_RAG_TIMEOUT  Ollama request timeout in seconds
  LOCAL_RAG_BACKEND  "python" or "numpy" to force a cosine backend
""".format(sep=os.pathsep, ollama=DEFAULT_OLLAMA, model=DEFAULT_MODEL)


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - not all streams support reconfigure
            pass


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer, got {!r}".format(value))
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1, got {}".format(number))
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-rag",
        description=(
            "Local semantic search for Markdown and plain-text notes. "
            "Embeddings are computed by a local Ollama server and stored in SQLite."
        ),
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s {}".format(__version__)
    )
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    subparsers.required = True

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db",
        metavar="PATH",
        default=None,
        help="SQLite index path (default: platform data dir, see README)",
    )
    common.add_argument(
        "--model",
        metavar="NAME",
        default=None,
        help="Ollama embedding model (default: {})".format(DEFAULT_MODEL),
    )
    common.add_argument(
        "--ollama",
        metavar="URL",
        default=None,
        help="Ollama base URL (default: {})".format(DEFAULT_OLLAMA),
    )

    p_index = subparsers.add_parser(
        "index",
        parents=[common],
        help="Incrementally index notes under one or more roots",
        description=(
            "Scan the configured roots and update the index. Only new or modified "
            "files are re-embedded; files deleted from disk are removed from the index."
        ),
    )
    p_index.add_argument(
        "--root",
        metavar="DIR",
        action="append",
        default=[],
        help="directory (or single file) to index; repeatable (overrides env/config)",
    )
    p_index.add_argument(
        "--force",
        action="store_true",
        help="re-embed every file even if mtime and size are unchanged",
    )
    p_index.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="print per-file progress to stderr",
    )

    p_search = subparsers.add_parser(
        "search",
        parents=[common],
        help="Search the index with a natural-language query",
        description="Embed QUERY locally and print the top matching chunks by cosine similarity.",
    )
    p_search.add_argument("query", metavar="QUERY", help="text to search for")
    p_search.add_argument(
        "-k",
        type=_positive_int,
        default=8,
        metavar="N",
        help="number of results to return (default: 8)",
    )
    p_search.add_argument(
        "--json", action="store_true", help="print results as a JSON array"
    )

    p_stats = subparsers.add_parser(
        "stats",
        parents=[common],
        help="Show file/chunk counts and index size",
        description="Show how many files and chunks are indexed and how large the database is.",
    )
    p_stats.add_argument(
        "--json", action="store_true", help="print statistics as a JSON object"
    )

    p_doctor = subparsers.add_parser(
        "doctor",
        parents=[common],
        help="Check Ollama, model, database path and optional NumPy",
        description=(
            "Run local diagnostics: Ollama reachability and model availability, "
            "database directory writability and embedding backend."
        ),
    )
    return parser


def _log_stderr(message: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    print("[{}] {}".format(stamp, message), file=sys.stderr, flush=True)


def _cmd_index(args: argparse.Namespace, settings: Any, config: dict) -> int:
    roots = resolve_roots(args.root, config)
    client = OllamaClient(settings.ollama, settings.model)
    summary = index_files(
        settings.db,
        client,
        roots,
        force=bool(args.force),
        log=_log_stderr if args.verbose else None,
    )
    for message in summary["messages"]:
        print("warning: {}".format(message), file=sys.stderr)
    print("Files found: {}".format(summary["files_found"]))
    print("Indexed: {}".format(summary["indexed"]))
    print("Unchanged: {}".format(summary["unchanged"]))
    print("Skipped: {}".format(summary["skipped"]))
    print("Removed: {}".format(summary["removed"]))
    print("Errors: {}".format(summary["errors"]))
    print("Chunks written: {}".format(summary["chunks_written"]))
    print("Database: {}".format(settings.db))
    return 0


def _cmd_search(args: argparse.Namespace, settings: Any, config: dict) -> int:
    query = (args.query or "").strip()
    if not query:
        raise LocalRagError("Search query must not be empty.")
    client = OllamaClient(settings.ollama, settings.model)
    results, _backend = search_index(
        settings.db, query, client, k=args.k, backend="auto"
    )
    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    if not results:
        print("No results.")
        return 0
    for position, item in enumerate(results, 1):
        location = "{}:{}-{}".format(item["path"], item["start_line"], item["end_line"])
        heading = "  ({})".format(item["heading"]) if item["heading"] else ""
        print("\n[{}] score={:.4f}  {}{}".format(position, item["score"], location, heading))
        print("    {}".format(item["snippet"]))
    return 0


def _cmd_stats(args: argparse.Namespace, settings: Any, config: dict) -> int:
    info = get_stats(settings.db)
    if args.json:
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    print("Database: {}".format(info["path"]))
    print("Files: {}".format(info["files"]))
    print("Chunks: {}".format(info["chunks"]))
    print("Size: {} bytes".format(info["db_bytes"]))
    return 0


def _cmd_doctor(args: argparse.Namespace, settings: Any, config: dict) -> int:
    ok = True
    print("local-rag doctor")
    print("  Config file: {} ({})".format(
        settings.config_path, "found" if settings.config_path.exists() else "not found, using defaults/env"
    ))
    print("  Database: {}".format(settings.db))
    print("  Ollama URL: {}".format(settings.ollama))
    print("  Embedding model: {}".format(settings.model))

    # 1. Ollama reachability + model.
    try:
        client = OllamaClient(settings.ollama, settings.model)
        probe_timeout = min(client.timeout, 15.0)
        vectors = client.embed(["local-rag doctor probe"], timeout=probe_timeout)
        dim = len(vectors[0]) if vectors else 0
        print("  [ok]   Ollama reachable and model responded ({} dimension(s))".format(dim))
    except LocalRagError as exc:
        ok = False
        print("  [fail] Ollama/model check: {}".format(exc))

    # 2. Database path writable.
    db_path = Path(settings.db)
    try:
        if db_path.exists() and db_path.is_dir():
            raise OSError("path is a directory")
        if os.name == "posix" and db_path.is_symlink() and not db_path.exists():
            raise OSError("path is a dangling symlink")
        db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=str(db_path.parent), prefix=".local-rag-write-test-", delete=True
        ) as handle:
            handle.write(b"ok")
            handle.flush()
        print("  [ok]   Database directory is writable: {}".format(db_path.parent))
        if os.name == "posix" and db_path.exists() and db_path.stat().st_mode & 0o077:
            print("  [warn] Existing database grants group/other permissions. "
                  "It contains note text; review its permissions and directory.")
    except OSError as exc:
        ok = False
        print("  [fail] Database path is not writable ({}): {}".format(db_path, exc))

    # 3. Optional NumPy fast path.
    np = _load_numpy()
    if np is not None:
        print("  [ok]   numpy {} available (fast cosine path)".format(getattr(np, "__version__", "?")))
    else:
        print("  [info] numpy not installed; using the pure-Python cosine fallback")

    # 4. Configured roots (informational).
    roots: List[str] = []
    try:
        roots = resolve_roots([], config)
    except LocalRagError:
        roots = []
    if roots:
        print("  [info] Roots configured: {}".format(len(roots)))
    else:
        print("  [info] No roots configured yet (pass --root DIR to `local-rag index`)")

    print("  Backend override env {}: {}".format(
        ENV_BACKEND, os.environ.get(ENV_BACKEND) or "(not set)"
    ))
    print("Result: {}".format("OK" if ok else "PROBLEMS FOUND"))
    return 0 if ok else 1


def _dispatch(args: argparse.Namespace) -> int:
    cfg_path = config_file_path()
    config = load_config_file(cfg_path)
    settings = resolve_settings(args, config, cfg_path=cfg_path)
    if args.command == "index":
        return _cmd_index(args, settings, config)
    if args.command == "search":
        return _cmd_search(args, settings, config)
    if args.command == "stats":
        return _cmd_stats(args, settings, config)
    if args.command == "doctor":
        return _cmd_doctor(args, settings, config)
    raise LocalRagError("Unknown command: {}".format(args.command))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. Returns a process exit code; expected errors print one line."""
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return _dispatch(args)
    except LocalRagError as exc:
        print("error: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
