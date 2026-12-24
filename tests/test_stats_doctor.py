"""Tests for `stats` and `doctor` commands."""

import json
import os
import stat
import unittest

from fake_ollama import FakeOllama
from testutil import CliTestCase, closed_port_url, run_cli


class StatsDoctorTests(CliTestCase):
    def _index_two_notes(self, server_url):
        self.write("notes/a.md", "# A\n\nfirst note with enough words for a chunk\n")
        self.write("notes/b.md", "# B\n\nsecond note with different words entirely\n")
        db = self.path("nested", "index.sqlite")
        code, out, err = run_cli(
            ["index", "--root", self.path("notes"), "--db", db, "--ollama", server_url]
        )
        self.assertEqual(code, 0, err)
        return db

    def test_stats_without_database_reports_zero_without_creating_file(self):
        db = self.path("absent.sqlite")
        code, out, err = run_cli(["stats", "--db", db, "--json"])
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual(info["path"], db)
        self.assertEqual(info["files"], 0)
        self.assertEqual(info["chunks"], 0)
        self.assertEqual(info["db_bytes"], 0)
        self.assertFalse(os.path.exists(db))

        code, out, err = run_cli(["stats", "--db", db])
        self.assertEqual(code, 0, err)
        self.assertIn("Files: 0", out)
        self.assertIn("Chunks: 0", out)
        self.assertIn("Size: 0 bytes", out)
        self.assertFalse(os.path.exists(db))

    def test_stats_after_indexing(self):
        with FakeOllama() as server:
            db = self._index_two_notes(server.url)
        code, out, err = run_cli(["stats", "--db", db, "--json"])
        self.assertEqual(code, 0, err)
        info = json.loads(out)
        self.assertEqual(info["files"], 2)
        self.assertEqual(info["chunks"], 2)
        self.assertEqual(info["db_bytes"], os.path.getsize(db))
        self.assertGreater(info["db_bytes"], 0)

        code, out, err = run_cli(["stats", "--db", db])
        self.assertEqual(code, 0, err)
        self.assertIn("Database: {}".format(db), out)
        self.assertIn("Files: 2", out)
        self.assertIn("Chunks: 2", out)
        self.assertIn("Size: {} bytes".format(os.path.getsize(db)), out)

    def test_stats_on_directory_db_path_errors(self):
        directory = self.path("adir")
        os.makedirs(directory)
        code, out, err = run_cli(["stats", "--db", directory])
        self.assertEqual(code, 1)
        self.assertIn("directory", err)
        self.assertNotIn("Traceback", err)

    def test_doctor_ok(self):
        with FakeOllama() as server:
            db = self.path("newdir", "index.sqlite")
            code, out, err = run_cli(["doctor", "--db", db, "--ollama", server.url])
        self.assertEqual(code, 0, out + err)
        self.assertIn("[ok]   Ollama reachable and model responded (64 dimension(s))", out)
        self.assertIn("[ok]   Database directory is writable", out)
        self.assertIn("Result: OK", out)
        self.assertIn("numpy", out)
        self.assertIn("local-rag doctor", out)
        self.assertTrue(os.path.isdir(os.path.dirname(db)))

    @unittest.skipUnless(os.name == "posix", "requires POSIX permissions")
    def test_doctor_creates_private_parent_and_warns_on_existing_shared_db(self):
        parent = self.path("newdir")
        db = os.path.join(parent, "index.sqlite")
        old_umask = os.umask(0o022)
        try:
            with FakeOllama() as server:
                code, out, err = run_cli(["doctor", "--db", db, "--ollama", server.url])
                self.assertEqual(code, 0, out + err)
                self.assertEqual(stat.S_IMODE(os.stat(parent).st_mode), 0o700)
                self.assertFalse(os.path.exists(db))
                # An existing wider mode must be diagnosed, not changed.
                self.write("newdir/index.sqlite", b"")
                os.chmod(db, 0o644)
                code, out, err = run_cli(["doctor", "--db", db, "--ollama", server.url])
                self.assertEqual(code, 0, out + err)
                self.assertIn("[warn] Existing database grants group/other permissions", out)
                self.assertEqual(stat.S_IMODE(os.stat(db).st_mode), 0o644)
        finally:
            os.umask(old_umask)

    def test_doctor_reports_missing_model(self):
        with FakeOllama(models={"some-other-model"}) as server:
            code, out, err = run_cli(
                ["doctor", "--db", self.path("idx.sqlite"), "--ollama", server.url]
            )
        self.assertEqual(code, 1)
        self.assertIn("[fail] Ollama/model check", out)
        self.assertIn("ollama pull embeddinggemma", out)
        self.assertIn("PROBLEMS FOUND", out)
        self.assertNotIn("Traceback", err)

    def test_doctor_reports_unreachable_ollama(self):
        code, out, err = run_cli(
            ["doctor", "--db", self.path("idx.sqlite"), "--ollama", closed_port_url()]
        )
        self.assertEqual(code, 1)
        self.assertIn("[fail] Ollama/model check", out)
        self.assertIn("Ollama", out)
        self.assertIn("Result: PROBLEMS FOUND", out)
        self.assertNotIn("Traceback", err)

    def test_doctor_reports_unwritable_database_path(self):
        blocker = self.write("blocker", "i am a file, not a directory\n")
        db = os.path.join(blocker, "sub", "index.sqlite")
        with FakeOllama() as server:
            code, out, err = run_cli(["doctor", "--db", db, "--ollama", server.url])
        self.assertEqual(code, 1)
        self.assertIn("[fail] Database path is not writable", out)
        self.assertIn("[ok]   Ollama reachable", out)
        self.assertIn("PROBLEMS FOUND", out)

    def test_doctor_reports_invalid_ollama_url(self):
        code, out, err = run_cli(
            ["doctor", "--db", self.path("idx.sqlite"), "--ollama", "ftp://example.invalid"]
        )
        self.assertEqual(code, 1)
        self.assertIn("Invalid Ollama URL", out)
        self.assertIn("PROBLEMS FOUND", out)
        self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
