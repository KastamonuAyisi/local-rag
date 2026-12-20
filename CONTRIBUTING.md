# Contributing

Thanks for your interest in contributing to **local-rag**! We welcome bug
reports, feature ideas, documentation fixes, and code changes.

## Ground rules

- Keep the project local-first and dependency-light: runtime code must use only
  the Python standard library (NumPy is an optional extra, never required).
- Never introduce cloud calls, telemetry, or secrets handling. Embeddings are
  computed by a local Ollama server only.
- Never render search snippets as HTML; they are plain text by design.

## Getting started

1. Fork and clone the repository.
2. Create a virtual environment:
   ```sh
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS / Linux
   source .venv/bin/activate
   ```
3. Install the package in editable mode (optionally with NumPy):
   ```sh
   pip install -e ".[speed]"
   ```

## Running the tests

The test suite is fully offline and needs no Ollama installation:

```sh
python -m unittest discover -s tests -v
```

Tests run on Windows, macOS, and Linux, on Python 3.11 through 3.13. They use
temporary directories only and never touch your real home directory.

## Style

- Follow [PEP 8](https://peps.python.org/pep-0008/).
- Keep functions small and side-effect free where practical.
- Prefer `pathlib` over `os.path` for new code.
- Write tests for any new behavior; match the existing `unittest` style.

## Pull requests

- Open an issue first for larger changes so we can agree on the approach.
- Keep changes focused; one PR, one concern.
- Make sure `python -m unittest discover -s tests -v` and
  `python -m compileall -q local_rag` pass before opening the PR.
- Update `CHANGELOG.md` under an "Unreleased" section for user-visible changes.

## Reporting security issues

Please see [SECURITY.md](SECURITY.md) and report vulnerabilities privately.
