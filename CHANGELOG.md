# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-20

### Added

- Initial release: local semantic search for Markdown and plain-text notes.
- Embedding via a local Ollama server (`/api/embed` with `/api/embeddings` fallback).
- SQLite storage (standard library `sqlite3`) with incremental indexing by mtime + size.
- Cosine-similarity search with a NumPy fast path and a pure-Python fallback.
- CLI: `index`, `search`, `stats`, and `doctor` commands.
- Configuration via CLI flags, environment variables, and a per-user JSON config file.
- Robust file handling: binary and oversized file detection, symlink skipping,
  skipped-directory pruning, per-file error isolation, and batch commits.
- Offline test suite with a deterministic fake Ollama server (`unittest` only).

[0.1.0]: https://github.com/KastamonuAyisi/local-rag/releases/tag/v0.1.0
