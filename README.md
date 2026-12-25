# local-rag

> Local semantic search for Markdown and plain-text notes — embeddings from a
> local Ollama server, stored in SQLite. Incremental, offline, no cloud.

[![CI](https://github.com/KastamonuAyisi/local-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/KastamonuAyisi/local-rag/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Zero deps](https://img.shields.io/badge/runtime%20deps-stdlib%20only-lightgrey.svg)](pyproject.toml)

**local-rag** turns a folder of notes into a searchable semantic index. It reads
`.md`, `.markdown`, and `.txt` files, splits them into heading-aware chunks,
embeds each chunk with a local Ollama model, and stores everything in a single
SQLite database. Searching embeds your query the same way and returns the most
similar chunks by cosine similarity.

- 🔒 **Private by design** — no API keys, no cloud calls, works fully offline
  after indexing.
- ⚡ **Incremental** — only new or changed files are re-embedded; deleted files
  are removed automatically.
- 🪶 **Dependency-light** — standard library only at runtime (NumPy is an
  optional speed-up).

---

## Contents

- [Requirements](#requirements)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Usage](#usage)
- [Configuration](#configuration)
- [How it works](#how-it-works)
- [Privacy](#privacy)
- [Limitations](#limitations)
- [Troubleshooting](#troubleshooting)
- [Development](#development)
- [Türkçe](#türkçe)
- [License](#license)

## Requirements

- Python **3.11** or newer.
- [Ollama](https://ollama.com/) running locally, with an embedding model pulled
  (default: `embeddinggemma`).

## Installation

### 1. Install Ollama and pull an embedding model

Follow the [Ollama install guide](https://ollama.com/download), then:

```sh
ollama pull embeddinggemma
ollama serve   # if it isn't already running
```

You can use any embedding model that Ollama supports, e.g. `nomic-embed-text`
or `mxbai-embed-large`:

```sh
ollama pull nomic-embed-text
```

### 2. Install local-rag

From the repository root:

```sh
pip install .
```

Or, for an isolated install with the `local-rag` command on your `PATH`:

```sh
pipx install .
```

To also install the optional NumPy fast path:

```sh
pip install ".[speed]"
```

Verify the install:

```sh
local-rag --version
```

## Quickstart

```sh
# Index your notes (repeat --root for multiple folders)
local-rag index --root ~/notes --root ~/Documents/journal

# Search
local-rag search "how does incremental indexing work" -k 5

# Machine-readable output
local-rag search "deploy checklist" --json

# Index stats
local-rag stats

# Diagnose your setup
local-rag doctor
```

## Usage

```
local-rag --help
local-rag <command> --help
```

### `index`

```
local-rag index [--root DIR ...] [--force] [--db PATH] [--model M] [--ollama URL] [--verbose]
```

Scans the configured roots and updates the index incrementally. Prints a
summary of files found, indexed, unchanged, skipped, removed, and errors, plus
the number of chunks written.

If some configured roots are unavailable, indexing continues for accessible
roots and preserves cached files in the unavailable roots. Search may return
stale content from them until they are accessible and indexed again. The
command warns when cached files are retained. To intentionally remove a root
from the index, omit it from the configured root list and re-index with the
roots you want to keep. If every configured root is unavailable, indexing
fails without pruning the index. An unexpected directory traversal error
(such as a permission error from the filesystem) aborts the entire index
update before opening the index. Retry after the scan error is resolved.
Previously cached results may still be searchable after a failed update.

A symbolic link supplied as a root (file or directory) is not followed;
it is treated as unavailable, with the same cache retention and warning.

- `--root DIR` — directory (or single file) to index; repeatable. Overrides
  `LOCAL_RAG_ROOTS` and the config file.
- `--force` — re-embed every file even if its mtime and size are unchanged.
- `--verbose` — print per-file progress to stderr.

### `search`

```
local-rag search QUERY [-k N] [--json] [--db PATH] [--model M] [--ollama URL]
```

Embeds `QUERY` and prints the top `N` matches with a score, `path:start-end`
location, heading, and a plain-text snippet. `--json` prints a JSON array of
`{score, path, start_line, end_line, heading, snippet}` objects.

### `stats`

```
local-rag stats [--db PATH] [--json]
```

Prints the database path, number of files and chunks, and database size. Does
not create the database if it doesn't exist.

### `doctor`

```
local-rag doctor [--db PATH] [--model M] [--ollama URL]
```

Checks Ollama reachability and model availability, whether the database
directory is writable, and whether NumPy is installed. Exits non-zero if any
check fails.

## Configuration

Settings are resolved with the following precedence (highest first): **CLI
flags → environment variables → config file → defaults**.

| Setting | CLI | Environment | Config key | Default |
| --- | --- | --- | --- | --- |
| Roots | `--root DIR` (repeatable) | `LOCAL_RAG_ROOTS` (`os.pathsep` separated) | `roots` | — (required) |
| Database | `--db PATH` | `LOCAL_RAG_DB` | `db` | platform data dir |
| Model | `--model NAME` | `RAG_EMBED_MODEL` | `model` | `embeddinggemma` |
| Ollama URL | `--ollama URL` | `OLLAMA_URL` | `ollama` | `http://127.0.0.1:11434` |
| Request timeout | — | `LOCAL_RAG_TIMEOUT` (seconds) | — | `180` |
| Cosine backend | — | `LOCAL_RAG_BACKEND` (`python`/`numpy`) | — | auto |

### Config file

- Windows: `%APPDATA%\local-rag\config.json`
- macOS / Linux: `~/.config/local-rag/config.json` (honours `XDG_CONFIG_HOME`)

```json
{
  "roots": ["~/notes", "~/Documents/journal"],
  "db": "~/index.sqlite",
  "model": "nomic-embed-text",
  "ollama": "http://127.0.0.1:11434"
}
```

### Default database location

- Windows: `%LOCALAPPDATA%\local-rag\index.sqlite`
- macOS / Linux: `~/.local/share/local-rag/index.sqlite` (honours `XDG_DATA_HOME`)

`--db PATH` overrides it; parent directories are created automatically.

If no roots are configured, `index` exits with a helpful error telling you to
pass `--root`, set `LOCAL_RAG_ROOTS`, or add `roots` to the config file.

## How it works

1. **Discover** — walk each root (skipping `.git`, `node_modules`,
   `__pycache__`, `.venv`, `dist`, `build`, symlinks, binaries, and files over
   500 KB), collecting `.md`, `.markdown`, and `.txt` files.
2. **Chunk** — split each file into line-based chunks of ~1,400 characters,
   carrying the nearest Markdown heading and a ~200-character overlap.
3. **Embed** — `POST` each batch of chunks to Ollama's `/api/embed` (falling
   back to the legacy `/api/embeddings`), returning float vectors.
4. **Store** — persist chunk text, line ranges, headings, and packed `float32`
   embeddings in SQLite. Each file is committed atomically; unchanged files
   (same mtime + size) are skipped and deleted files are removed.
5. **Search** — embed the query and rank stored vectors by cosine similarity,
   using NumPy when available and a pure-Python implementation otherwise.

## Privacy

- All embedding and search happens on your machine via your local Ollama
  server. Nothing is sent to a cloud service, and there are no API keys.
- Proxy environment variables are ignored for Ollama requests.
- Your notes stay on disk; only the index (chunk text + embeddings) is written
  to the SQLite database you configure. On POSIX systems, a new database is
  created with owner-only permissions (0600 or stricter), and its newly created
  immediate parent directory uses 0700 or stricter. Existing file and directory
  permissions are not changed. Run `local-rag doctor` to check for overly broad
  permissions on an existing database; if necessary, restrict access to the
  database and its directory (including any SQLite journal, WAL or shared-memory
  files) while no process is using it, or rebuild in a trusted private directory.
  Windows users should review the database's filesystem ACLs. An index is
  a separate copy of note text; search does not recheck the source file's
  permissions or existence. A source permission change is not a revocation
  mechanism for cached text. Restrict access to the database itself and
  deliberately remove or rebuild the index when previously indexed content
  must no longer be available.
- Search snippets are plain text and are never interpreted as HTML.

## Limitations

- Requires a running Ollama server; indexing and searching need it online.
- Whole files are chunked at ~1,400 characters; very large files (>500 KB) are
  skipped by design.
- Only `.md`, `.markdown`, and `.txt` are indexed by default.
- The index is not encrypted; treat the SQLite database like the notes it
  contains.
- Embedding dimensions must be consistent; a model change with a different
  output size requires re-indexing (`--force`).

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `error: Could not reach Ollama ...` | Start Ollama: `ollama serve`; check `--ollama` / `OLLAMA_URL`. |
| `error: Model 'embeddinggemma' is not available ...` | `ollama pull embeddinggemma` (or your `--model`). |
| `error: Index is empty ...` | Run `local-rag index --root ...` first. |
| `error: No roots configured` | Pass `--root`, set `LOCAL_RAG_ROOTS`, or add `roots` to the config file. |
| Search results look off | Pull a larger model, or check chunk/heading output with `--verbose`. |
| Slow search with many chunks | Install NumPy: `pip install "local-rag[speed]"`. |

Run `local-rag doctor` for a one-shot diagnostic.

## Development

```sh
python -m unittest discover -s tests -v
python -m compileall -q local_rag
```

The test suite is fully offline: it uses a deterministic in-process fake Ollama
server and temporary directories, so it never needs Ollama or writes to your
home directory. See [CONTRIBUTING.md](CONTRIBUTING.md) and
[SECURITY.md](SECURITY.md).

---

## Türkçe

**local-rag**, Markdown ve düz metin notlarınız için yerel anlamsal arama
yapar. Notlar başlık bilgili parçalara bölünür, yerel Ollama sunucusuyla
(`embeddinggemma` varsayılan) vektöre çevrilir ve SQLite'ta saklanır. Arama,
sorguyu aynı şekilde vektöre çevirip kosinüs benzerliğiyle sıralar.

- **Tamamen yerel ve çevrimdışı** — bulut yok, API anahtarı yok.
- **Artımlı** — yalnız değişen dosyalar yeniden işlenir, silinenler indeksten
  düşer.
- **Bağımlılıksız** — çalışma zamanında yalnız standart kütüphane (NumPy
  isteğe bağlı hızlandırma).

Kurulum:

```sh
ollama pull embeddinggemma
pip install .          # veya: pipx install .
local-rag index --root ~/notlar
local-rag search "yedekleme planı" -k 5
local-rag stats
local-rag doctor
```

Yapılandırma dosyası: Windows'ta `%APPDATA%\local-rag\config.json`,
Linux/macOS'ta `~/.config/local-rag/config.json` (örnek için
[Configuration](#configuration) bölümüne bakın).

## License

[MIT](LICENSE) © 2026 [KastamonuAyisi](https://github.com/KastamonuAyisi).

## Security & contributing

- [SECURITY.md](SECURITY.md) — how to report vulnerabilities.
- [CONTRIBUTING.md](CONTRIBUTING.md) — how to get involved.
