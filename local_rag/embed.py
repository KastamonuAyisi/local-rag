"""Minimal Ollama HTTP client (standard library only, local endpoint only)."""

from __future__ import annotations

import http.client
import json
import math
import os
import socket
import urllib.error
import urllib.request
from typing import Any, List, Mapping, Optional, Sequence
from urllib.parse import urlparse

from .errors import ConfigError, OllamaError

DEFAULT_TIMEOUT = 180.0
MAX_RESPONSE_BYTES = 64 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 8192
ENV_TIMEOUT = "LOCAL_RAG_TIMEOUT"


class _EndpointMissing(OllamaError):
    """HTTP 404 from an Ollama endpoint (unsupported route or unknown model)."""

    def __init__(self, message: str, detail: str = "") -> None:
        super().__init__(message)
        self.detail = detail


def validate_ollama_url(url: str) -> str:
    """Validate an http(s) base URL and return it without a trailing slash."""
    text = (url or "").strip()
    parsed = urlparse(text)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ConfigError(
            "Invalid Ollama URL {!r}: expected an http:// or https:// URL such as "
            "http://127.0.0.1:11434.".format(url)
        )
    if any(ch.isspace() for ch in text):
        raise ConfigError("Invalid Ollama URL {!r}: whitespace is not allowed.".format(url))
    return text.rstrip("/")


def resolve_timeout(timeout: Optional[float] = None, env: Optional[Mapping[str, str]] = None) -> float:
    """Resolve the HTTP timeout in seconds from argument, env or default."""
    if timeout is not None:
        if timeout <= 0:
            raise ConfigError("Timeout must be a positive number of seconds.")
        return float(timeout)
    env = os.environ if env is None else env
    raw = (env.get(ENV_TIMEOUT) or "").strip()
    if not raw:
        return DEFAULT_TIMEOUT
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(
            "{} must be a positive number of seconds, got {!r}.".format(ENV_TIMEOUT, raw)
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ConfigError(
            "{} must be a positive number of seconds, got {!r}.".format(ENV_TIMEOUT, raw)
        )
    return value


def _check_vectors(raw: Any, expected_count: int) -> List[List[float]]:
    if not isinstance(raw, list):
        raise OllamaError("Ollama returned no embeddings (empty or malformed response).")
    if len(raw) != expected_count:
        raise OllamaError(
            "Ollama returned {} embedding(s) for {} input(s).".format(len(raw), expected_count)
        )
    vectors: List[List[float]] = []
    dim: Optional[int] = None
    for item in raw:
        if not isinstance(item, list) or not item:
            raise OllamaError("Ollama returned an empty or malformed embedding vector.")
        if dim is None:
            dim = len(item)
        elif len(item) != dim:
            raise OllamaError(
                "Ollama returned vectors with inconsistent dimensions ({} vs {}).".format(dim, len(item))
            )
        vec: List[float] = []
        for value in item:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise OllamaError("Ollama returned a non-numeric embedding value.")
            number = float(value)
            if not math.isfinite(number):
                raise OllamaError("Ollama returned a non-finite embedding value.")
            vec.append(number)
        vectors.append(vec)
    return vectors


class OllamaClient:
    """Talks to a local Ollama server: /api/embed with /api/embeddings fallback."""

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: Optional[float] = None,
        max_response_bytes: int = MAX_RESPONSE_BYTES,
    ) -> None:
        self.base_url = validate_ollama_url(base_url)
        clean_model = (model or "").strip()
        if not clean_model:
            raise ConfigError("Embedding model name must not be empty (use --model or RAG_EMBED_MODEL).")
        self.model = clean_model
        self.timeout = resolve_timeout(timeout)
        self.max_response_bytes = int(max_response_bytes)
        # Talk directly to the configured host; never route through env proxies.
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _post_json(self, path: str, payload: dict, timeout: Optional[float] = None) -> Any:
        url = self.base_url + path
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(url, data=body, method="POST")
        request.add_header("Content-Type", "application/json")
        request.add_header("Accept", "application/json")
        wait = self.timeout if timeout is None else float(timeout)
        try:
            with self._opener.open(request, timeout=wait) as response:
                raw = response.read(self.max_response_bytes + 1)
        except urllib.error.HTTPError as exc:
            try:
                detail_bytes = exc.read(MAX_ERROR_BODY_BYTES)
                detail = detail_bytes.decode("utf-8", "replace").strip()
            except Exception:
                detail = ""
            finally:
                try:
                    exc.close()
                except Exception:
                    pass
            message = "Ollama at {} returned HTTP {} for {}: {}".format(
                self.base_url, exc.code, path, detail[:300] or exc.reason
            )
            if exc.code == 404:
                raise _EndpointMissing(message, detail) from None
            raise OllamaError(message) from None
        except (socket.timeout, TimeoutError) as exc:
            raise OllamaError(
                "Timed out after {:g}s waiting for Ollama at {}. Is the model '{}' loaded?".format(
                    wait, self.base_url, self.model
                )
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, (socket.timeout, TimeoutError)):
                raise OllamaError(
                    "Timed out after {:g}s waiting for Ollama at {}.".format(wait, self.base_url)
                ) from exc
            raise OllamaError(
                "Could not reach Ollama at {} ({}). Is Ollama running? "
                "Start it with `ollama serve`.".format(self.base_url, exc.reason)
            ) from exc
        except (http.client.HTTPException, ConnectionError, OSError) as exc:
            raise OllamaError(
                "Could not reach Ollama at {} ({}). Is Ollama running? "
                "Start it with `ollama serve`.".format(self.base_url, exc)
            ) from exc

        if len(raw) > self.max_response_bytes:
            raise OllamaError(
                "Ollama response exceeded the {} byte limit.".format(self.max_response_bytes)
            )
        try:
            return json.loads(raw.decode("utf-8", "replace"))
        except ValueError as exc:
            raise OllamaError("Ollama returned invalid JSON from {}: {}".format(path, exc)) from exc

    @staticmethod
    def _model_hint(model: str, detail: str) -> Optional[str]:
        if "model" in detail.lower() and "not found" in detail.lower():
            return "Model '{}' is not available in Ollama. Pull it with `ollama pull {}`.".format(
                model, model
            )
        return None

    def _embed_legacy(self, texts: Sequence[str], timeout: Optional[float]) -> List[List[float]]:
        """Fallback for older Ollama servers: POST /api/embeddings one prompt at a time."""
        vectors: List[List[float]] = []
        for text in texts:
            data = self._post_json(
                "/api/embeddings", {"model": self.model, "prompt": text}, timeout=timeout
            )
            if not isinstance(data, dict) or "embedding" not in data:
                raise OllamaError("Ollama returned no embedding from /api/embeddings.")
            vectors.extend(_check_vectors([data["embedding"]], 1))
        return vectors

    def embed(self, texts: Sequence[str], timeout: Optional[float] = None) -> List[List[float]]:
        """Return one embedding vector per input text."""
        items = list(texts)
        if not items:
            return []
        try:
            data = self._post_json(
                "/api/embed", {"model": self.model, "input": items}, timeout=timeout
            )
            if not isinstance(data, dict) or "embeddings" not in data:
                raise OllamaError("Ollama returned an unexpected response from /api/embed.")
            return _check_vectors(data["embeddings"], len(items))
        except _EndpointMissing as first:
            hint = self._model_hint(self.model, first.detail)
            if hint:
                raise OllamaError(hint) from None
            try:
                return self._embed_legacy(items, timeout)
            except _EndpointMissing as second:
                detail = second.detail or first.detail
                hint = self._model_hint(self.model, detail)
                if hint:
                    raise OllamaError(hint) from None
                raise OllamaError(
                    "Ollama at {} does not support /api/embed or /api/embeddings "
                    "(HTTP 404{}). Upgrade Ollama or check the URL.".format(
                        self.base_url, (": " + detail[:200]) if detail else ""
                    )
                ) from None
