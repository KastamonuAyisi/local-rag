"""Tests for incremental indexing, file discovery and embedding transport."""

import os
import sqlite3
import unittest
from unittest import mock

from fake_ollama import FakeOllama
from testutil import CliTestCase, closed_port_url, run_cli

from local_rag.embed import OllamaClient
from local_rag.errors import LocalRagError, OllamaError
from local_rag.store import MAX_FILE_BYTES, get_stats


class IndexTests(CliTestCase):
    def _db(self, name="index.sqlite"):
        return self.path(name)

    def _build_notes(self):
        self.write("notes/a.md", "# Alpha\n\nalpha beta gamma apples and oranges\n")
        self.write("notes/sub/b.txt", "banana bread recipe with flour and sugar\n")
        self.write("notes/pictures/pic.png", b"\x89PNG\r\n\x1a\nnot a note")
        self.write("notes/binary.md", b"hello\x00\x00binary payload")
        self.write("notes/huge.txt", "x" * (MAX_FILE_BYTES + 10))
        for ignored in ("node_modules", ".git", "__pycache__", ".venv", "dist", "build"):
            self.write("notes/{}/ignored.md".format(ignored), "# ignored\ncontent\n")
        return self.path("notes")

    def test_incremental_cycle(self):
        notes = self._build_notes()
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 3", out)  # a.md, binary.md, sub/b.txt (huge/png filtered)
            self.assertIn("Indexed: 2", out)
            self.assertIn("Skipped: 1", out)
            self.assertIn("Errors: 0", out)
            self.assertIn("Chunks written: 2", out)
            self.assertEqual(server.embed_calls, 2)  # one request per indexed file
            self.assertEqual(len(server.inputs), 2)
            self.assertTrue(any(text.startswith("Alpha\n# Alpha") for text in server.inputs))
            self.assertTrue(any("banana bread recipe" in text for text in server.inputs))

            info = get_stats(db)
            self.assertEqual(info["files"], 2)
            self.assertEqual(info["chunks"], 2)
            con = sqlite3.connect(db)
            paths = [row[0] for row in con.execute("SELECT path FROM files ORDER BY path")]
            con.close()
            self.assertEqual(paths, sorted(paths))
            self.assertTrue(all(not p.endswith(("ignored.md", "pic.png", "huge.txt")) for p in paths))
            self.assertFalse(any("huge.txt" in p or "ignored.md" in p for p in paths))
            self.assertFalse(any("binary.md" in p for p in paths))

            # 2nd run: unchanged files must not be re-embedded.
            server.reset()
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 0", out)
            self.assertIn("Unchanged: 2", out)
            self.assertIn("Skipped: 1", out)
            self.assertEqual(server.embed_calls, 0)

            # Modify one file: only it is re-embedded.
            self.write(
                "notes/a.md",
                "# Alpha v2\n\nalpha beta gamma delta epsilon updated content here\n",
            )
            server.reset()
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 1", out)
            self.assertIn("Unchanged: 1", out)
            self.assertIn("Skipped: 1", out)
            self.assertEqual(len(server.inputs), 1)
            self.assertTrue(server.inputs[0].startswith("Alpha v2\n"))

            # Delete one file: its rows disappear from the index.
            os.remove(self.path("notes", "sub", "b.txt"))
            server.reset()
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 1", out)
            self.assertIn("Indexed: 0", out)
            self.assertEqual(server.embed_calls, 0)
            info = get_stats(db)
            self.assertEqual(info["files"], 1)
            self.assertEqual(info["chunks"], 1)
            con = sqlite3.connect(db)
            chunk_paths = {row[0] for row in con.execute("SELECT DISTINCT path FROM chunks")}
            con.close()
            self.assertEqual(len(chunk_paths), 1)
            self.assertFalse(any(p.endswith("b.txt") for p in chunk_paths))

    def test_force_reembeds_everything(self):
        notes = self._build_notes()
        db = self._db()
        with FakeOllama() as server:
            code, _, err = run_cli(["index", "--root", notes, "--db", db, "--ollama", server.url])
            self.assertEqual(code, 0, err)
            server.reset()
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url, "--force", "--verbose"]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 2", out)
            self.assertIn("Unchanged: 0", out)
            self.assertEqual(len(server.inputs), 2)
            self.assertIn("chunk(s)", err)
            self.assertRegex(err, r"\[\d\d:\d\d:\d\d\]")

    def test_overlapping_and_duplicate_roots_are_deduped(self):
        notes = self._build_notes()
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                [
                    "index",
                    "--root", notes,
                    "--root", notes + os.sep,
                    "--root", self.path("notes", "sub"),
                    "--root", self.path("notes", "nested", ".."),
                    "--db", db,
                    "--ollama", server.url,
                ]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 3", out)
            self.assertIn("Indexed: 2", out)
            self.assertEqual(get_stats(db)["files"], 2)
            self.assertEqual(len(server.inputs), 2)

    def test_single_file_root(self):
        single = self.write("single/only.md", "# Only\n\njust one file is indexed here\n")
        self.write("single/other.md", "# Other\n\nshould not be indexed right now\n")
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                ["index", "--root", single, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 1", out)
            self.assertIn("Indexed: 1", out)
            info = get_stats(db)
            self.assertEqual((info["files"], info["chunks"]), (1, 1))

    def test_missing_roots(self):
        notes = self._build_notes()
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                [
                    "index",
                    "--root", self.path("does-not-exist"),
                    "--root", notes,
                    "--db", db,
                    "--ollama", server.url,
                ]
            )
            self.assertEqual(code, 0)
            self.assertIn("warning: Root does not exist", err)
            self.assertIn("Indexed: 2", out)

            missing_only_db = self._db("missing.sqlite")
            code, out, err = run_cli(
                [
                    "index",
                    "--root", self.path("nope"),
                    "--db", missing_only_db,
                    "--ollama", server.url,
                ]
            )
            self.assertEqual(code, 1)
            self.assertIn("None of the configured roots exist", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(missing_only_db))

    def test_empty_root_creates_empty_index(self):
        empty = self.path("empty")
        os.makedirs(empty)
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                ["index", "--root", empty, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 0", out)
            info = get_stats(db)
            self.assertEqual((info["files"], info["chunks"]), (0, 0))

    def test_symlinked_directories_are_skipped(self):
        notes = self.path("notes")
        os.makedirs(notes)
        self.write("notes/real.md", "# Real\n\nreal content lives here\n")
        outside = self.path("outside")
        os.makedirs(outside)
        with open(os.path.join(outside, "secret.md"), "w", encoding="utf-8") as handle:
            handle.write("# Secret\n\noutside the root, must not be indexed\n")
        try:
            os.symlink(outside, os.path.join(notes, "linked-outside"), target_is_directory=True)
            os.symlink(notes, os.path.join(notes, "loop"), target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            self.skipTest("symlinks are not available here: {}".format(exc))
        db = self._db()
        with FakeOllama() as server:
            code, out, err = run_cli(
                ["index", "--root", notes, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Files found: 1", out)
            self.assertIn("Indexed: 1", out)
            con = sqlite3.connect(db)
            paths = [row[0] for row in con.execute("SELECT path FROM files")]
            con.close()
            self.assertEqual(len(paths), 1)
            self.assertTrue(paths[0].endswith("real.md"))

    def test_binary_file_detected_after_read_removes_stale_rows(self):
        # A file that turns binary after being indexed must lose its stale chunks.
        target = self.write("notes/change.md", "# Note\n\noriginal text content\n")
        db = self._db()
        with FakeOllama() as server:
            code, _, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual(get_stats(db)["files"], 1)
            with open(target, "wb") as handle:
                handle.write(b"\x00\x01\x02binary now\x00\x00")
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Skipped: 1", out)
            info = get_stats(db)
            self.assertEqual((info["files"], info["chunks"]), (0, 0))

    def test_per_file_errors_do_not_abort(self):
        self.write("notes/good.md", "# Good\n\ngood content for embedding here\n")
        self.write("notes/bad.md", "# BADMARKER\n\nthis one triggers a parse failure\n")
        db = self._db()
        from local_rag import store as store_module

        real_chunk_text = store_module.chunk_text

        def flaky(text, *args, **kwargs):
            if "BADMARKER" in text:
                raise ValueError("simulated parse failure")
            return real_chunk_text(text, *args, **kwargs)

        with FakeOllama() as server, mock.patch.object(store_module, "chunk_text", side_effect=flaky):
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0)
            self.assertIn("Indexed: 1", out)
            self.assertIn("Errors: 1", out)
            self.assertIn("warning: Error indexing", err)
            self.assertIn("simulated parse failure", err)
            info = get_stats(db)
            self.assertEqual((info["files"], info["chunks"]), (1, 1))

    def test_ollama_unreachable_exits_cleanly(self):
        self.write("notes/a.md", "# Alpha\n\nsome content to embed here\n")
        db = self._db()
        url = closed_port_url()
        with mock.patch.dict(os.environ, {"LOCAL_RAG_TIMEOUT": "3"}):
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", url]
            )
        self.assertEqual(code, 1)
        self.assertIn("error:", err)
        self.assertIn("Ollama", err)
        self.assertIn("ollama serve", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(out, "")
        # Nothing partially written for the failed file.
        info = get_stats(db)
        self.assertEqual((info["files"], info["chunks"]), (0, 0))

    def test_legacy_embeddings_endpoint_fallback(self):
        self.write("notes/a.md", "# Alpha\n\nalpha beta gamma content\n")
        self.write("notes/b.txt", "banana bread recipe\n")
        db = self._db()
        with FakeOllama(embed_404=True) as server:
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 2", out)
            paths = [path for path, _ in server.requests]
            self.assertIn("/api/embed", paths)
            self.assertEqual(paths.count("/api/embeddings"), 2)
            self.assertEqual(get_stats(db)["chunks"], 2)

            server.reset()
            code, out, err = run_cli(
                ["search", "banana bread", "--db", db, "--ollama", server.url, "--json"]
            )
            self.assertEqual(code, 0, err)
            self.assertEqual([path for path, _ in server.requests], ["/api/embed", "/api/embeddings"])
            import json
            results = json.loads(out)
            self.assertTrue(results[0]["path"].endswith("b.txt"))

    def test_missing_model_gives_pull_hint(self):
        self.write("notes/a.md", "# Alpha\n\nsome content to embed here\n")
        db = self._db()
        with FakeOllama(models={"other-model"}) as server:
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 1)
            self.assertIn("ollama pull embeddinggemma", err)
            self.assertNotIn("Traceback", err)
            paths = [path for path, _ in server.requests]
            self.assertEqual(paths, ["/api/embed"])

    def test_http_error_is_reported(self):
        self.write("notes/a.md", "# Alpha\n\nsome content to embed here\n")
        db = self._db()
        with FakeOllama(fail_status=500) as server:
            code, out, err = run_cli(
                ["index", "--root", self.path("notes"), "--db", db, "--ollama", server.url]
            )
        self.assertEqual(code, 1)
        self.assertIn("HTTP 500", err)
        self.assertNotIn("Traceback", err)

    def test_both_endpoints_missing_is_reported(self):
        with FakeOllama(embed_404=True, embeddings_404=True) as server:
            client = OllamaClient(server.url, "embeddinggemma", timeout=5)
            with self.assertRaises(OllamaError) as ctx:
                client.embed(["hello"])
            self.assertIn("does not support", str(ctx.exception))
            self.assertIn("404", str(ctx.exception))

    def test_response_size_cap(self):
        with FakeOllama(oversized=True) as server:
            client = OllamaClient(server.url, "embeddinggemma", timeout=5, max_response_bytes=1024)
            with self.assertRaises(OllamaError) as ctx:
                client.embed(["hello"])
            self.assertIn("exceeded", str(ctx.exception))

    def test_invalid_json_response(self):
        with mock.patch("urllib.request.build_opener") as opener_factory:
            response = mock.MagicMock()
            response.__enter__.return_value = response
            response.read.return_value = b"not json"
            opener_factory.return_value.open.return_value = response
            client = OllamaClient("http://127.0.0.1:9", "embeddinggemma", timeout=1)
            with self.assertRaises(OllamaError) as ctx:
                client.embed(["hello"])
            self.assertIn("invalid JSON", str(ctx.exception))

    def test_invalid_embedding_payloads(self):
        class StubClient(OllamaClient):
            def __init__(self, payload):
                super().__init__("http://127.0.0.1:9", "m", timeout=1)
                self.payload = payload
                self.calls = 0

            def _post_json(self, path, payload, timeout=None):
                self.calls += 1
                return self.payload

        bad_payloads = [
            {},
            {"embeddings": []},
            {"embeddings": [[1.0, 2.0]]},  # count mismatch for 2 inputs? see below
        ]
        for payload in bad_payloads:
            client = StubClient(payload)
            with self.assertRaises(OllamaError):
                client.embed(["a", "b"])
        for payload in (
            {"embeddings": [[]]},
            {"embeddings": [["x"]]},
            {"embeddings": [[1.0, "x"]]},
            {"embeddings": [[float("nan")]]},
            {"embeddings": [[1.0, 2.0], [1.0]]},
        ):
            client = StubClient(payload)
            with self.assertRaises(OllamaError):
                client.embed(["a", "b"] if len(payload.get("embeddings", [])) == 2 else ["a"])


class EmbeddingClientTests(unittest.TestCase):
    def test_empty_input_makes_no_request(self):
        client = OllamaClient("http://127.0.0.1:9", "embeddinggemma")
        self.assertEqual(client.embed([]), [])

    def test_validation_errors(self):
        with self.assertRaises(LocalRagError):
            OllamaClient("ftp://127.0.0.1:11434", "m")
        with self.assertRaises(LocalRagError):
            OllamaClient("not-a-url", "m")
        with self.assertRaises(LocalRagError):
            OllamaClient("http://127.0.0.1:11434", "  ")

    def test_timeout_resolution(self):
        with mock.patch.dict(os.environ, {"LOCAL_RAG_TIMEOUT": "abc"}):
            with self.assertRaises(LocalRagError):
                OllamaClient("http://127.0.0.1:11434", "m")
        with mock.patch.dict(os.environ, {"LOCAL_RAG_TIMEOUT": "7.5"}):
            self.assertEqual(OllamaClient("http://127.0.0.1:11434", "m").timeout, 7.5)
        with mock.patch.dict(os.environ, {"LOCAL_RAG_TIMEOUT": "-1"}):
            with self.assertRaises(LocalRagError):
                OllamaClient("http://127.0.0.1:11434", "m")


if __name__ == "__main__":
    unittest.main()
