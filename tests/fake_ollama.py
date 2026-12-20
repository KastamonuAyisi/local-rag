"""Deterministic fake Ollama server used by the offline test-suite.

Embeddings are hashed bag-of-words vectors: identical texts produce identical
vectors (cosine 1.0) and texts sharing words are more similar than unrelated
ones, which makes ranking assertions meaningful without any model download.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

DIM = 64
TOKEN_RE = re.compile(r"[0-9A-Za-z_]+", re.UNICODE)
MODEL_RE = re.compile(r"[0-9A-Za-z_.\-]+", re.UNICODE)


def embed_text(text: str) -> list:
    """Deterministic 64-dimensional embedding derived from lowercased tokens."""
    vector = [0.0] * DIM
    tokens = TOKEN_RE.findall(str(text).lower())
    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % DIM
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    if not any(vector):
        digest = hashlib.md5(str(text).encode("utf-8")).digest()
        vector[0] = 1.0
        vector[1] = (digest[0] + 1) / 256.0
    norm = sum(value * value for value in vector) ** 0.5
    return [round(value / norm, 6) for value in vector]


class FakeOllama:
    """Threaded HTTP server on 127.0.0.1:0 that mimics Ollama's embed API."""

    def __init__(
        self,
        models=None,
        embed_404: bool = False,
        embeddings_404: bool = False,
        oversized: bool = False,
        fail_status=None,
        delay: float = 0.0,
    ) -> None:
        self.models = set(models) if models is not None else None
        self.embed_404 = embed_404
        self.embeddings_404 = embeddings_404
        self.oversized = oversized
        self.fail_status = fail_status
        self.delay = delay
        self.requests = []
        self.embed_calls = 0
        self.inputs = []
        self._lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self.httpd.daemon_threads = True
        self.url = "http://127.0.0.1:{}".format(self.httpd.server_address[1])
        self._thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )

    def _make_handler(self):
        owner = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):  # noqa: A002 - stdlib signature
                return None

            def _send(self, status: int, payload, raw=None) -> None:
                if raw is None:
                    raw = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                try:
                    self.wfile.write(raw)
                except OSError:
                    pass

            def do_POST(self):  # noqa: N802 - stdlib naming
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length > 0 else b""
                try:
                    payload = json.loads(body.decode("utf-8"))
                except ValueError:
                    self._send(400, {"error": "invalid json"})
                    return
                path = urlparse(self.path).path
                with owner._lock:
                    owner.requests.append((path, payload))
                if owner.delay:
                    time.sleep(owner.delay)
                if owner.fail_status:
                    self._send(owner.fail_status, {"error": "simulated failure"})
                    return
                if owner.oversized:
                    raw = b'{"embeddings":[[' + b"1.0," * 100000 + b"1.0]]}"
                    self._send(200, None, raw=raw)
                    return
                model = payload.get("model", "")
                if path == "/api/embed":
                    if owner.embed_404:
                        self._send(404, {"error": "not found"})
                        return
                    if owner.models is not None and model not in owner.models:
                        self._send(404, {"error": "model '{}' not found".format(model)})
                        return
                    raw_input = payload.get("input", [])
                    texts = [raw_input] if isinstance(raw_input, str) else list(raw_input)
                    with owner._lock:
                        owner.embed_calls += 1
                        owner.inputs.extend(texts)
                    embeddings = [embed_text(text) for text in texts]
                    self._send(200, {"model": model, "embeddings": embeddings})
                elif path == "/api/embeddings":
                    if owner.embeddings_404:
                        self._send(404, {"error": "not found"})
                        return
                    if owner.models is not None and model not in owner.models:
                        self._send(404, {"error": "model '{}' not found".format(model)})
                        return
                    prompt = payload.get("prompt", "")
                    with owner._lock:
                        owner.embed_calls += 1
                        owner.inputs.append(prompt)
                    self._send(200, {"embedding": embed_text(prompt)})
                else:
                    self._send(404, {"error": "unknown endpoint"})

        return Handler

    def reset(self) -> None:
        with self._lock:
            self.requests = []
            self.embed_calls = 0
            self.inputs = []

    def start(self):
        self._thread.start()
        return self

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self._thread.join(timeout=5)

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc_info):
        self.close()
        return False
