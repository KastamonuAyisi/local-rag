"""Tests for search ranking, output formats and NumPy / pure-Python backends."""

import json
import os
import sqlite3
import unittest
from unittest import mock

from fake_ollama import FakeOllama
from testutil import CliTestCase, run_cli

from local_rag.embed import OllamaClient
from local_rag.errors import LocalRagError
from local_rag.search import make_snippet, rank, search_index
from local_rag.store import vec_to_blob


class SearchTests(CliTestCase):
    DOCS = {
        "fruit.md": "# Fruit\n\napple banana cherry grape melon\n",
        "space.md": "# Space\n\nrocket orbit planet launch mission\n",
        "cooking.md": "# Cooking\n\nflour sugar oven bread dough\n",
    }

    def setUp(self):
        super().setUp()
        self.root = self.path("docs")
        for name, content in self.DOCS.items():
            self.write(os.path.join("docs", name), content)
        self.db = self.path("index.sqlite")
        self.server = FakeOllama().start()
        self.addCleanup(self.server.close)
        code, out, err = run_cli(
            ["index", "--root", self.root, "--db", self.db, "--ollama", self.server.url]
        )
        self.assertEqual(code, 0, err)
        self.server.reset()

    def test_search_ranking_human_output(self):
        code, out, err = run_cli(
            ["search", "rocket orbit planet launch mission", "--db", self.db, "--ollama", self.server.url]
        )
        self.assertEqual(code, 0, err)
        self.assertIn("score=", out)
        self.assertIn("space.md:1-3", out)
        self.assertIn("(Space)", out)
        self.assertIn("rocket orbit planet launch mission", out)
        first_line = next(line for line in out.splitlines() if line.startswith("[1]"))
        self.assertIn("space.md", first_line)
        # results appear in descending score order
        scores = [
            float(line.split("score=")[1].split()[0])
            for line in out.splitlines()
            if "score=" in line
        ]
        self.assertEqual(len(scores), 3)
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_search_json_output(self):
        code, out, err = run_cli(
            [
                "search", "apple banana cherry grape melon",
                "-k", "2",
                "--json",
                "--db", self.db,
                "--ollama", self.server.url,
            ]
        )
        self.assertEqual(code, 0, err)
        results = json.loads(out)
        self.assertEqual(len(results), 2)
        self.assertEqual(
            set(results[0].keys()),
            {"score", "path", "start_line", "end_line", "heading", "snippet"},
        )
        self.assertTrue(results[0]["path"].endswith("fruit.md"))
        self.assertEqual(results[0]["heading"], "Fruit")
        self.assertEqual(results[0]["start_line"], 1)
        self.assertEqual(results[0]["end_line"], 3)
        self.assertEqual(results[0]["snippet"], "# Fruit apple banana cherry grape melon")
        self.assertGreater(results[0]["score"], 0.7)
        self.assertGreater(results[0]["score"], results[1]["score"])
        self.assertIsInstance(results[0]["score"], float)

    def test_search_k_one_returns_single_result(self):
        code, out, err = run_cli(
            ["search", "flour sugar oven bread dough", "-k", "1", "--json",
             "--db", self.db, "--ollama", self.server.url]
        )
        self.assertEqual(code, 0, err)
        results = json.loads(out)
        self.assertEqual(len(results), 1)
        self.assertTrue(results[0]["path"].endswith("cooking.md"))

    def test_search_empty_query(self):
        code, out, err = run_cli(
            ["search", "   ", "--db", self.db, "--ollama", self.server.url]
        )
        self.assertEqual(code, 1)
        self.assertIn("must not be empty", err)
        self.assertEqual(out, "")

    def test_search_missing_database(self):
        missing = self.path("nope.sqlite")
        code, out, err = run_cli(
            ["search", "anything", "--db", missing, "--ollama", self.server.url]
        )
        self.assertEqual(code, 1)
        self.assertIn("Index not found", err)
        self.assertIn("local-rag index", err)
        self.assertNotIn("Traceback", err)
        self.assertFalse(os.path.exists(missing))
        self.assertEqual(self.server.requests, [])  # failed before calling Ollama

    def test_search_empty_index(self):
        empty = self.path("empty.sqlite")
        con = sqlite3.connect(empty)
        con.execute("CREATE TABLE files(path TEXT PRIMARY KEY, mtime REAL, size INTEGER, sha TEXT)")
        con.execute(
            "CREATE TABLE chunks(id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT, "
            "start_line INTEGER, end_line INTEGER, heading TEXT, text TEXT, embedding BLOB, dim INTEGER)"
        )
        con.commit()
        con.close()
        code, out, err = run_cli(
            ["search", "anything", "--db", empty, "--ollama", self.server.url]
        )
        self.assertEqual(code, 1)
        self.assertIn("Index is empty", err)
        self.assertNotIn("Traceback", err)
        self.assertEqual(self.server.requests, [])

    def test_search_ollama_unreachable_is_clean_error(self):
        code, out, err = run_cli(
            ["search", "rocket", "--db", self.db, "--ollama", "http://127.0.0.1:9"]
        )
        self.assertEqual(code, 1)
        self.assertIn("Ollama", err)
        self.assertNotIn("Traceback", err)

    def test_invalid_k_is_rejected_by_argparse(self):
        with self.assertRaises(SystemExit) as ctx:
            run_cli(["search", "rocket", "-k", "0", "--db", self.db])
        self.assertEqual(ctx.exception.code, 2)

    def test_python_and_numpy_backends_agree(self):
        client = OllamaClient(self.server.url, "embeddinggemma")
        py_results, py_backend = search_index(self.db, "rocket orbit", client, k=3, backend="python")
        self.assertEqual(py_backend, "python")
        self.assertEqual(len(py_results), 3)
        self.assertTrue(py_results[0]["path"].endswith("space.md"))

        try:
            import numpy  # noqa: F401
        except Exception:
            with self.assertRaises(LocalRagError):
                search_index(self.db, "rocket orbit", client, k=3, backend="numpy")
            return

        np_results, np_backend = search_index(self.db, "rocket orbit", client, k=3, backend="numpy")
        self.assertEqual(np_backend, "numpy")
        self.assertEqual(
            [item["path"] for item in py_results], [item["path"] for item in np_results]
        )
        for left, right in zip(py_results, np_results):
            self.assertAlmostEqual(left["score"], right["score"], places=3)

    def test_backend_env_override_and_auto(self):
        client = OllamaClient(self.server.url, "embeddinggemma")
        with mock.patch.dict(os.environ, {"LOCAL_RAG_BACKEND": "python"}):
            results, backend = search_index(self.db, "rocket", client, k=1)
            self.assertEqual(backend, "python")
            self.assertTrue(results[0]["path"].endswith("space.md"))
        with mock.patch.dict(os.environ, {"LOCAL_RAG_BACKEND": ""}):
            results, backend = search_index(self.db, "rocket", client, k=1)
            try:
                import numpy  # noqa: F401
                expected = "numpy"
            except Exception:
                expected = "python"
            self.assertEqual(backend, expected)

    def test_rank_ordering_ties_and_mismatched_dimensions(self):
        rows = [
            ("b.md", 1, 1, "", "exact b", vec_to_blob([1.0, 0.0])),
            ("a.md", 1, 1, "", "exact a", vec_to_blob([1.0, 0.0])),
            ("c.md", 1, 1, "", "orthogonal", vec_to_blob([0.0, 1.0])),
            ("d.md", 1, 1, "", "opposite", vec_to_blob([-1.0, 0.0])),
            ("e.md", 1, 1, "", "zero", vec_to_blob([0.0, 0.0])),
            ("f.md", 1, 1, "", "wrong dimension", vec_to_blob([1.0, 0.0, 0.0])),
            ("g.md", 1, 1, "", "garbage blob", b"\x01\x02"),
        ]
        backends = ["python"]
        try:
            import numpy  # noqa: F401
            backends.append("numpy")
        except Exception:
            pass
        for backend in backends:
            results, used = rank([1.0, 0.0], rows, k=10, backend=backend)
            self.assertEqual(used, backend)
            self.assertEqual([r["path"] for r in results], ["a.md", "b.md", "c.md", "e.md", "d.md"])
            self.assertEqual([r["score"] for r in results], [1.0, 1.0, 0.0, 0.0, -1.0])

    def test_rank_returns_more_than_eight_when_requested(self):
        rows = [
            ("doc-{:02d}.md".format(i), 1, 1, "", "text {}".format(i), vec_to_blob([1.0, 0.0]))
            for i in range(12)
        ]
        results, _ = rank([1.0, 0.0], rows, k=12, backend="python")
        self.assertEqual(len(results), 12)
        self.assertEqual(results[0]["path"], "doc-00.md")

    def test_rank_requires_numpy_for_numpy_backend(self):
        with mock.patch("local_rag.search._load_numpy", return_value=None):
            with self.assertRaises(LocalRagError):
                rank([1.0], [], k=1, backend="numpy")
            results, used = rank([1.0], [("a.md", 1, 1, "", "x", vec_to_blob([1.0]))], k=1, backend="auto")
            self.assertEqual(used, "python")
            self.assertEqual(len(results), 1)

    def test_snippet_collapses_whitespace_and_truncates(self):
        self.assertEqual(make_snippet("a\n\n  b\tc"), "a b c")
        long_text = " ".join(["word"] * 300)
        snippet = make_snippet(long_text, limit=50)
        self.assertLessEqual(len(snippet), 50)
        self.assertTrue(snippet.endswith("..."))


if __name__ == "__main__":
    unittest.main()
