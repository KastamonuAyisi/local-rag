"""Configuration discovery: CLI flags, environment variables, config file, defaults."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .errors import ConfigError

APP_NAME = "local-rag"
DEFAULT_MODEL = "embeddinggemma"
DEFAULT_OLLAMA = "http://127.0.0.1:11434"

ENV_ROOTS = "LOCAL_RAG_ROOTS"
ENV_DB = "LOCAL_RAG_DB"
ENV_OLLAMA = "OLLAMA_URL"
ENV_MODEL = "RAG_EMBED_MODEL"


def config_file_path() -> Path:
    """Return the per-user config file path for the current platform."""
    if os.name == "nt":
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / APP_NAME / "config.json"
        return Path.home() / "AppData" / "Roaming" / APP_NAME / "config.json"
    base = os.environ.get("XDG_CONFIG_HOME")
    if base:
        return Path(base) / APP_NAME / "config.json"
    return Path.home() / ".config" / APP_NAME / "config.json"


def default_db_path() -> Path:
    """Return the default SQLite index path for the current platform."""
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / APP_NAME / "index.sqlite"
        return Path.home() / "AppData" / "Local" / APP_NAME / "index.sqlite"
    base = os.environ.get("XDG_DATA_HOME")
    if base:
        return Path(base) / APP_NAME / "index.sqlite"
    return Path.home() / ".local" / "share" / APP_NAME / "index.sqlite"


@dataclass
class Settings:
    """Fully resolved runtime settings for a single CLI invocation."""

    db: Path
    model: str
    ollama: str
    config_path: Path


def _non_empty_str(value: Any, key: str, source: Path) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(
            "Config key '{}' in {} must be a non-empty string.".format(key, source)
        )
    return value.strip()


def load_config_file(path: Optional[Path] = None) -> Dict[str, Any]:
    """Read and validate the JSON config file. Returns {} when it does not exist."""
    cfg_path = Path(path) if path is not None else config_file_path()
    if not cfg_path.exists():
        return {}
    try:
        raw = cfg_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError("Cannot read config file {}: {}".format(cfg_path, exc)) from exc
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise ConfigError("Invalid JSON in config file {}: {}".format(cfg_path, exc)) from exc
    if not isinstance(data, dict):
        raise ConfigError("Config file {} must contain a JSON object.".format(cfg_path))

    clean: Dict[str, Any] = {}
    if "roots" in data:
        roots = data["roots"]
        if not isinstance(roots, list) or not all(
            isinstance(item, str) and item.strip() for item in roots
        ):
            raise ConfigError(
                "Config key 'roots' in {} must be a list of non-empty strings.".format(cfg_path)
            )
        clean["roots"] = [item.strip() for item in roots]
    for key in ("db", "model", "ollama"):
        if key in data:
            clean[key] = _non_empty_str(data[key], key, cfg_path)
    return clean


def _env_value(env: Mapping[str, str], key: str) -> str:
    return (env.get(key) or "").strip()


def resolve_settings(
    args: Any,
    config: Mapping[str, Any],
    env: Optional[Mapping[str, str]] = None,
    cfg_path: Optional[Path] = None,
) -> Settings:
    """Resolve db/model/ollama with precedence: CLI > env > config file > default."""
    env = os.environ if env is None else env
    path = Path(cfg_path) if cfg_path is not None else config_file_path()

    db_value = getattr(args, "db", None) or _env_value(env, ENV_DB) or config.get("db")
    if db_value:
        db = Path(os.path.expanduser(str(db_value)))
    else:
        db = default_db_path()

    model = (
        getattr(args, "model", None)
        or _env_value(env, ENV_MODEL)
        or config.get("model")
        or DEFAULT_MODEL
    )
    ollama = (
        getattr(args, "ollama", None)
        or _env_value(env, ENV_OLLAMA)
        or config.get("ollama")
        or DEFAULT_OLLAMA
    )
    return Settings(
        db=db,
        model=str(model).strip(),
        ollama=str(ollama).strip(),
        config_path=path,
    )


def normalize_roots(roots: Sequence[str]) -> List[str]:
    """Expand, absolutize and de-duplicate roots, preserving order."""
    out: List[str] = []
    seen = set()
    for root in roots:
        if not isinstance(root, str):
            continue
        text = root.strip()
        if not text:
            continue
        full = os.path.abspath(os.path.expanduser(text))
        key = os.path.normcase(full)
        if key in seen:
            continue
        seen.add(key)
        out.append(full)
    return out


def resolve_roots(
    cli_roots: Optional[Sequence[str]],
    config: Mapping[str, Any],
    env: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Resolve roots with precedence: --root > LOCAL_RAG_ROOTS > config file.

    Raises ConfigError when no roots are configured.
    """
    env = os.environ if env is None else env
    candidates: Sequence[str]
    if cli_roots:
        candidates = list(cli_roots)
    else:
        env_roots = env.get(ENV_ROOTS) or ""
        parts = [part.strip() for part in env_roots.split(os.pathsep) if part.strip()]
        if parts:
            candidates = parts
        else:
            candidates = list(config.get("roots") or [])
    roots = normalize_roots(candidates)
    if not roots:
        raise ConfigError(
            "No roots configured. Pass --root DIR (repeatable), set "
            "{} ({} separated), or add a \"roots\" list to {}.".format(
                ENV_ROOTS, os.pathsep, config_file_path()
            )
        )
    return roots
