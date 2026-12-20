"""Shared test helpers: isolated environment, CLI runner, closed-port URL."""

from __future__ import annotations

import contextlib
import io
import os
import socket
import tempfile
import unittest
from unittest import mock

from local_rag import cli


@contextlib.contextmanager
def isolated_env(base: str):
    """Point every user/config/data directory at *base* and clear RAG env vars."""
    home = os.path.join(base, "home")
    appdata = os.path.join(base, "appdata")
    localappdata = os.path.join(base, "localappdata")
    xdg_config = os.path.join(base, "xdg-config")
    xdg_data = os.path.join(base, "xdg-data")
    for path in (home, appdata, localappdata, xdg_config, xdg_data):
        os.makedirs(path, exist_ok=True)
    updates = {
        "HOME": home,
        "USERPROFILE": home,
        "APPDATA": appdata,
        "LOCALAPPDATA": localappdata,
        "XDG_CONFIG_HOME": xdg_config,
        "XDG_DATA_HOME": xdg_data,
    }
    with mock.patch.dict(os.environ, updates):
        for key in (
            "LOCAL_RAG_ROOTS",
            "LOCAL_RAG_DB",
            "OLLAMA_URL",
            "RAG_EMBED_MODEL",
            "LOCAL_RAG_BACKEND",
            "LOCAL_RAG_TIMEOUT",
        ):
            os.environ.pop(key, None)
        yield


def run_cli(argv):
    """Run cli.main in-process and capture (exit_code, stdout, stderr)."""
    out = io.StringIO()
    err = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


def closed_port_url() -> str:
    """Return an http URL on a local port that is (almost certainly) not listening."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return "http://127.0.0.1:{}".format(port)


class CliTestCase(unittest.TestCase):
    """Base class with a temp dir and an isolated home/config/data environment."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory(prefix="local-rag-test-")
        self.base = self._tmp.name
        self.addCleanup(self._tmp.cleanup)
        # Keep the context manager alive on self: a generator-based context
        # manager that is garbage-collected would exit and undo the patching.
        self._env_cm = isolated_env(self.base)
        self._env_cm.__enter__()
        self.addCleanup(self._env_cm.__exit__, None, None, None)
        self.home = os.path.join(self.base, "home")

    def path(self, *parts: str) -> str:
        return os.path.join(self.base, *parts)

    def write(self, relative: str, content, mode: str = "w") -> str:
        full = os.path.join(self.base, relative)
        os.makedirs(os.path.dirname(full), exist_ok=True)
        if isinstance(content, bytes):
            with open(full, "wb") as handle:
                handle.write(content)
        else:
            with open(full, mode, encoding="utf-8", newline="\n") as handle:
                handle.write(content)
        return full
