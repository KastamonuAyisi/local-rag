"""Allow running the package with ``python -m local_rag``."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
