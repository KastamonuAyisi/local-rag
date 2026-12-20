"""Tests for configuration resolution, precedence, errors and CLI basics."""

import json
import os
import subprocess
import sys
import unittest
from unittest import mock

from fake_ollama import FakeOllama
from testutil import CliTestCase, run_cli

from local_rag import __version__
from local_rag.config import (
    config_file_path,
    default_db_path,
    load_config_file,
    resolve_roots,
)
from local_rag.errors import ConfigError
from local_rag.store import get_stats

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class ConfigTests(CliTestCase):
    def _write_config(self, data) -> str:
        path = config_file_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            if isinstance(data, str):
                handle.write(data)
            else:
                json.dump(data, handle)
        return str(path)

    def test_platform_paths_are_isolated(self):
        if os.name == "nt":
            self.assertEqual(
                os.path.abspath(str(default_db_path())),
                os.path.abspath(os.path.join(os.environ["LOCALAPPDATA"], "local-rag", "index.sqlite")),
            )
            self.assertEqual(
                os.path.abspath(str(config_file_path())),
                os.path.abspath(os.path.join(os.environ["APPDATA"], "local-rag", "config.json")),
            )
        else:
            self.assertEqual(
                os.path.abspath(str(default_db_path())),
                os.path.abspath(os.path.join(os.environ["XDG_DATA_HOME"], "local-rag", "index.sqlite")),
            )
            self.assertEqual(
                os.path.abspath(str(config_file_path())),
                os.path.abspath(os.path.join(os.environ["XDG_CONFIG_HOME"], "local-rag", "config.json")),
            )
        self.assertTrue(os.path.abspath(str(default_db_path())).startswith(self.base))

    def test_no_roots_configured_is_an_error(self):
        code, out, err = run_cli(["index"])
        self.assertEqual(code, 1)
        self.assertIn("No roots configured", err)
        self.assertIn("--root", err)
        self.assertIn("LOCAL_RAG_ROOTS", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out, "")
        self.assertFalse(default_db_path().exists())

    def test_blank_cli_root_is_an_error(self):
        code, out, err = run_cli(["index", "--root", "   "])
        self.assertEqual(code, 1)
        self.assertIn("No roots configured", err)

    def test_cli_roots_create_nested_db_and_use_fake_ollama(self):
        self.write("notes/one.md", "# One\n\nfirst note content here\n")
        self.write("notes/two.txt", "second note content lives here\n")
        db = self.path("nested", "deeper", "index.sqlite")
        with FakeOllama() as server:
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 2", out)
            self.assertTrue(os.path.isfile(db))
            self.assertEqual(get_stats(db)["files"], 2)

    def test_env_roots_override_config_and_cli_overrides_env(self):
        self.write("from_env/a.md", "# Env\n\ncontent from the environment root\n")
        self.write("from_config/b.md", "# Config\n\ncontent from the config root\n")
        self.write("from_cli/c.md", "# Cli\n\ncontent from the command line root\n")
        db = self.path("index.sqlite")
        self._write_config(
            {"roots": [self.path("from_config")], "db": db, "ollama": "http://127.0.0.1:9"}
        )
        with FakeOllama() as server:
            env = {"LOCAL_RAG_ROOTS": self.path("from_env"), "OLLAMA_URL": server.url}
            # Env roots and OLLAMA_URL beat config file values.
            with mock.patch.dict(os.environ, env):
                code, out, err = run_cli(["index"])
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 1", out)
            con_paths = self._indexed_paths(db)
            self.assertEqual(len(con_paths), 1)
            self.assertTrue(con_paths[0].endswith("from_env" + os.sep + "a.md"))

            # CLI --root beats LOCAL_RAG_ROOTS; CLI --ollama beats OLLAMA_URL.
            with mock.patch.dict(os.environ, env):
                code, out, err = run_cli(
                    ["index", "--root", self.path("from_cli"), "--ollama", server.url]
                )
            self.assertEqual(code, 0, err)
            con_paths = self._indexed_paths(db)
            self.assertEqual(len(con_paths), 1)
            self.assertTrue(con_paths[0].endswith("from_cli" + os.sep + "c.md"))

    def _indexed_paths(self, db):
        import sqlite3

        con = sqlite3.connect(db)
        try:
            return [row[0] for row in con.execute("SELECT path FROM files ORDER BY path")]
        finally:
            con.close()

    def test_config_file_end_to_end_with_default_db_path(self):
        self.write("notes/a.md", "# Config\n\nconfigured through the config file\n")
        cfg = self._write_config({"roots": [self.path("notes")]})
        with FakeOllama() as server:
            self._rewrite_config_with_ollama(cfg, server.url, "config-model")
            code, out, err = run_cli(["index"])
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 1", out)
            self.assertEqual(server.requests[-1][1]["model"], "config-model")
            self.assertIn(str(default_db_path()), out)
            self.assertTrue(default_db_path().is_file())
            info = get_stats(default_db_path())
            self.assertEqual((info["files"], info["chunks"]), (1, 1))

            # CLI --db overrides the config file database.
            other_db = self.path("other.sqlite")
            code, out, err = run_cli(["index", "--db", other_db, "--model", "cli-model"])
            self.assertEqual(code, 0, err)
            self.assertEqual(server.requests[-1][1]["model"], "cli-model")
            self.assertTrue(os.path.isfile(other_db))

            # Environment variables override the config file too.
            with mock.patch.dict(
                os.environ, {"RAG_EMBED_MODEL": "env-model", "OLLAMA_URL": server.url}
            ):
                code, out, err = run_cli(["index", "--db", other_db, "--force"])
            self.assertEqual(code, 0, err)
            self.assertEqual(server.requests[-1][1]["model"], "env-model")

    def _rewrite_config_with_ollama(self, cfg, url, model):
        with open(cfg, "w", encoding="utf-8") as handle:
            json.dump(
                {"roots": [self.path("notes")], "ollama": url, "model": model}, handle
            )

    def test_invalid_config_file_errors(self):
        cfg_path = self._write_config("{not valid json")
        code, out, err = run_cli(["index"])
        self.assertEqual(code, 1)
        self.assertIn("Invalid JSON", err)
        self.assertIn(cfg_path, err)
        self.assertNotIn("Traceback", err)

        self._write_config(["not", "an", "object"])
        code, _, err = run_cli(["stats"])
        self.assertEqual(code, 1)
        self.assertIn("JSON object", err)

        self._write_config({"roots": "should-be-a-list"})
        code, _, err = run_cli(["index"])
        self.assertEqual(code, 1)
        self.assertIn("'roots'", err)

        self._write_config({"roots": [123]})
        with self.assertRaises(ConfigError):
            load_config_file()

    def test_load_config_file_missing_returns_empty(self):
        self.assertEqual(load_config_file(), {})
        with self.assertRaises(ConfigError):
            load_config_file(__file__)  # exists, but is not valid JSON
        valid = self._write_config({"roots": ["~/notes"], "unknown_key": True})
        self.assertEqual(load_config_file(valid), {"roots": ["~/notes"]})

    def test_resolve_roots_edge_cases(self):
        env = {"LOCAL_RAG_ROOTS": os.pathsep.join(["  ", ""])}
        with self.assertRaises(ConfigError):
            resolve_roots([], {}, env=env)
        with self.assertRaises(ConfigError):
            resolve_roots([], {"roots": []}, env={})
        roots = resolve_roots([], {"roots": ["~"]}, env={})
        self.assertEqual(roots, [os.path.abspath(os.path.expanduser("~"))])

    def test_invalid_ollama_url_errors(self):
        self.write("notes/a.md", "# Note\n\ncontent here for indexing\n")
        for bad in ("ftp://127.0.0.1:11434", "not a url", "127.0.0.1:11434"):
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", self.path("i.sqlite"), "--ollama", bad]
            )
            self.assertEqual(code, 1)
            self.assertIn("Invalid Ollama URL", err)
            self.assertNotIn("Traceback", err)

    def test_failed_root_still_errors_before_contacting_ollama(self):
        # Root existence is checked before any network call.
        code, out, err = run_cli(
            ["index", "--root", self.path("missing"), "--ollama", "http://127.0.0.1:9"]
        )
        self.assertEqual(code, 1)
        self.assertIn("None of the configured roots exist", err)

    def test_version_and_help(self):
        with self.assertRaises(SystemExit) as ctx:
            run_cli(["--version"])
        self.assertEqual(ctx.exception.code, 0)
        with self.assertRaises(SystemExit) as ctx:
            run_cli(["--help"])
        self.assertEqual(ctx.exception.code, 0)
        with self.assertRaises(SystemExit) as ctx:
            run_cli(["index", "--help"])
        self.assertEqual(ctx.exception.code, 0)

    def test_help_and_version_text(self):
        import contextlib
        import io

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            from local_rag.cli import main

            main(["--version"])
        self.assertEqual(out.getvalue().strip(), "local-rag {}".format(__version__))

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            from local_rag.cli import main

            main(["--help"])
        help_text = out.getvalue()
        for command in ("index", "search", "stats", "doctor"):
            self.assertIn(command, help_text)
        self.assertIn("LOCAL_RAG_ROOTS", help_text)

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            from local_rag.cli import main

            main(["search", "--help"])
        self.assertIn("--json", out.getvalue())
        self.assertIn("-k", out.getvalue())

    def test_python_m_local_rag(self):
        env = dict(os.environ)
        out = subprocess.run(
            [sys.executable, "-m", "local_rag", "--version"],
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "local-rag {}".format(__version__))

    def test_python_m_local_rag_index_no_roots(self):
        out = subprocess.run(
            [sys.executable, "-m", "local_rag", "index"],
            cwd=REPO_ROOT,
            env=dict(os.environ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=60,
        )
        self.assertEqual(out.returncode, 1)
        self.assertIn("No roots configured", out.stderr)
        self.assertNotIn("Traceback", out.stderr)


if __name__ == "__main__":
    unittest.main()
