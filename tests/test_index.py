"""Tests for incremental indexing, file discovery and embedding transport."""

import json
import os
import sqlite3
import stat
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

    @unittest.skipUnless(os.name == "posix", "requires POSIX permissions")
    def test_new_index_permissions_keep_note_text_private(self):
        marker = "SYNTHETIC_CONFIDENTIAL_NOTE"
        note = self.write("notes/private.md", "# Note\n\n{}\n".format(marker))
        os.chmod(note, 0o600)
        db = self.path("new-index-dir", "index.sqlite")
        old_umask = os.umask(0o022)
        try:
            with FakeOllama() as server:
                code, _, err = run_cli(
                    ["index", "--root", note, "--db", db, "--ollama", server.url]
                )
                self.assertEqual(code, 0, err)
                con = sqlite3.connect(db)
                try:
                    self.assertIn(marker, con.execute("SELECT text FROM chunks").fetchone()[0])
                    self.assertEqual(stat.S_IMODE(os.stat(db).st_mode), 0o600)
                    self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(db)).st_mode), 0o700)
                    # SQLite's transaction journal must inherit the private
                    # database mode, because it can also contain note text.
                    con.execute("PRAGMA journal_mode=DELETE")
                    con.execute("UPDATE chunks SET text='temporary test value'")
                    self.assertEqual(stat.S_IMODE(os.stat(db + "-journal").st_mode), 0o600)
                    con.rollback()
                finally:
                    con.close()
                # Reindexing an existing, explicitly shared database must not
                # silently change its permissions or its existing directory.
                os.chmod(db, 0o640)
                os.chmod(os.path.dirname(db), 0o750)
                code, _, err = run_cli(
                    ["index", "--root", note, "--db", db, "--ollama", server.url, "--force"]
                )
                self.assertEqual(code, 0, err)
                self.assertEqual(stat.S_IMODE(os.stat(db).st_mode), 0o640)
                self.assertEqual(stat.S_IMODE(os.stat(os.path.dirname(db)).st_mode), 0o750)
        finally:
            os.umask(old_umask)

    @unittest.skipUnless(os.name == "posix", "requires POSIX symlinks")
    def test_dangling_database_symlink_does_not_create_target(self):
        note = self.write("notes/private.md", "# Note\n\nprivate synthetic content\n")
        db = self._db()
        target = self.path("missing-target.sqlite")
        os.symlink(target, db)
        with FakeOllama() as server:
            code, _, err = run_cli(
                ["index", "--root", note, "--db", db, "--ollama", server.url]
            )
            self.assertEqual(code, 1)
            self.assertIn("dangling symlink", err)
            self.assertTrue(os.path.islink(db))
            self.assertFalse(os.path.exists(target))
            self.assertEqual(server.embed_calls, 0)
            code, out, err = run_cli(["doctor", "--db", db, "--ollama", server.url])
            self.assertEqual(code, 1, out + err)
            self.assertIn("path is a dangling symlink", out)
            self.assertFalse(os.path.exists(target))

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

    def test_directory_traversal_error_aborts_without_pruning(self):
        notes = self.path("notes")
        hidden = self.write("notes/blocked/hidden.txt", "synthetic cached note")
        visible = self.write("notes/visible.md", "synthetic visible note")
        deleted = self.write("notes/deleted.md", "synthetic deleted note")
        blocked = self.path("notes", "blocked")
        db = self._db()
        args = ["index", "--root", notes, "--db", db]
        def embed(_client, texts):
            return [[1.0, 2.0, 3.0] for _ in texts]
        with mock.patch.object(OllamaClient, "embed", autospec=True, side_effect=embed):
            self.assertEqual(run_cli(args)[0], 0)
            os.remove(deleted)
            with open(db, "rb") as handle:
                original = handle.read()

            def partial_walk(root, topdown=True, followlinks=False, onerror=None):
                yield root, ["blocked"], [os.path.basename(visible)]
                onerror(PermissionError(13, "synthetic PermissionError", blocked))

            with mock.patch("local_rag.store.os.walk", side_effect=partial_walk):
                code, out, err = run_cli(args)
            self.assertEqual(code, 1, out + err)
            self.assertIn("Directory traversal failed; index not updated", err)
            self.assertIn("Previously cached results may remain searchable", err)
            with open(db, "rb") as handle:
                self.assertEqual(handle.read(), original)

            # Recovery is a successful scan: genuine deletions are pruned.
            os.remove(hidden)
            code, out, err = run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 2", out)
            self.assertEqual(get_stats(db)["files"], 1)

    def test_directory_root_error_aborts_even_with_other_scanned_root(self):
        notes = self.path("notes")
        self.write("notes/hidden.md", "synthetic cached note")
        other = self.path("other")
        self.write("other/visible.md", "synthetic visible note")
        deleted = self.write("other/deleted.md", "synthetic deleted note")
        db = self._db()
        args = ["index", "--root", other, "--root", notes, "--db", db]
        real_walk = os.walk

        def partial_walk(root, topdown=True, followlinks=False, onerror=None):
            if root == notes:
                onerror(PermissionError(13, "synthetic PermissionError", root))
                return
            yield from real_walk(root, topdown=topdown, followlinks=followlinks, onerror=onerror)

        def embed(_client, texts):
            return [[1.0, 2.0, 3.0] for _ in texts]
        with mock.patch.object(OllamaClient, "embed", autospec=True, side_effect=embed):
            self.assertEqual(run_cli(args)[0], 0)
            os.remove(deleted)
            with open(db, "rb") as handle:
                original = handle.read()
            with mock.patch("local_rag.store.os.walk", side_effect=partial_walk):
                code, out, err = run_cli(args)
                self.assertEqual(code, 1, out + err)
                self.assertIn("Directory traversal failed; index not updated", err)
                code, out, err = run_cli(["index", "--root", notes, "--db", db])
                self.assertEqual(code, 1, out + err)
            with open(db, "rb") as handle:
                self.assertEqual(handle.read(), original)
            code, out, err = run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 1", out)
            self.assertEqual(get_stats(db)["files"], 2)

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

    def test_missing_root_preserves_cache_but_prunes_scanned_root(self):
        # Similar path prefixes must not prevent real deletions in a
        # different, available root.
        cached = self.write("archive/cached.md", "# Note\n\nretained synthetic archive material\n")
        deleted = self.write("archive-old/deleted.md", "# Note\n\ncontent intentionally deleted\n")
        active = self.write("archive-old/active.md", "# Note\n\nactive synthetic note material\n")
        # SQLite stores absolute paths normalized by file discovery. Match
        # that spelling on Windows too, where the fixture uses slash paths.
        cached = os.path.abspath(cached)
        active = os.path.abspath(active)
        archive = self.path("archive")
        active_root = self.path("archive-old")
        db = self._db()

        def snapshot():
            con = sqlite3.connect(db)
            try:
                return (
                    con.execute("SELECT * FROM files WHERE path=?", (cached,)).fetchall(),
                    con.execute("SELECT * FROM chunks WHERE path=?", (cached,)).fetchall(),
                )
            finally:
                con.close()

        with FakeOllama() as server:
            args = [
                "index", "--root", archive, "--root", active_root,
                "--db", db, "--ollama", server.url,
            ]
            code, out, err = run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 3", out)
            before = snapshot()
            self.assertTrue(before[0] and before[1])

            os.rename(archive, self.path("disconnected-archive"))
            os.remove(deleted)
            server.reset()
            code, out, err = run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 1", out)
            self.assertIn("Unchanged: 1", out)
            self.assertIn("Root does not exist", err)
            self.assertIn("Retained 1 cached file(s)", err)
            self.assertIn("search results may be stale", err)
            self.assertEqual(server.embed_calls, 0)
            self.assertEqual(snapshot(), before)
            self.assertEqual(get_stats(db)["files"], 2)
            con = sqlite3.connect(db)
            try:
                self.assertEqual(
                    {r[0] for r in con.execute("SELECT path FROM files")}, {cached, active}
                )
                self.assertEqual(
                    {r[0] for r in con.execute("SELECT DISTINCT path FROM chunks")}, {cached, active}
                )
            finally:
                con.close()

            code, out, err = run_cli(
                ["search", "retained synthetic archive material", "--db", db,
                 "--ollama", server.url, "--json"]
            )
            self.assertEqual(code, 0, err)
            self.assertIn(cached, [result["path"] for result in json.loads(out)])

            # A restored root can be scanned and omissions are deletions.
            os.rename(self.path("disconnected-archive"), archive)
            os.remove(cached)
            server.reset()
            code, out, err = run_cli(args)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 1", out)
            self.assertNotIn("Retained", err)
            self.assertEqual(snapshot(), ([], []))
            self.assertEqual(get_stats(db)["files"], 1)
            self.assertEqual(server.embed_calls, 0)

    def test_missing_single_file_root_and_explicit_root_removal(self):
        cached = self.write("single.md", "# Note\n\nretained synthetic file root\n")
        available = self.write("other/available.md", "# Note\n\nother synthetic note content\n")
        db = self._db()
        with FakeOllama() as server:
            base = ["--db", db, "--ollama", server.url]
            code, out, err = run_cli(["index", "--root", cached, "--root", available] + base)
            self.assertEqual(code, 0, err)
            self.assertIn("Indexed: 2", out)
            os.rename(cached, self.path("detached.md"))
            server.reset()
            code, out, err = run_cli(["index", "--root", cached, "--root", available] + base)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 0", out)
            self.assertIn("Retained 1 cached file(s)", err)
            self.assertEqual(get_stats(db)["files"], 2)

            # All configured roots missing still fails without changing data.
            code, _, err = run_cli(["index", "--root", cached] + base)
            self.assertEqual(code, 1)
            self.assertIn("None of the configured roots exist", err)
            self.assertEqual(get_stats(db)["files"], 2)
            self.assertEqual(server.embed_calls, 0)

            # Explicitly omitting a previously indexed root still prunes it.
            code, out, err = run_cli(["index", "--root", available] + base)
            self.assertEqual(code, 0, err)
            self.assertIn("Removed: 1", out)
            self.assertNotIn("Retained", err)
            self.assertEqual(get_stats(db)["files"], 1)
            self.assertEqual(server.embed_calls, 0)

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

    def test_explicit_link_roots_are_unavailable(self):
        marker = "SYNTHETIC_LINK_TARGET_NOT_FOR_INDEXING"
        self.write("outside/secret.md", "# Secret\n\n{}\n".format(marker))
        allowed = self.write("notes/real.md", "# Real\n\nordinary allowed note content\n")
        linked_dir = self.path("linked-outside")
        linked_file = self.path("linked-secret.md")
        try:
            os.symlink(self.path("outside"), linked_dir, target_is_directory=True)
            os.symlink(self.path("outside", "secret.md"), linked_file)
        except (OSError, NotImplementedError) as exc:
            self.skipTest("symlinks are not available here: {}".format(exc))

        with FakeOllama() as server:
            db = self._db()
            code, out, err = run_cli([
                "index", "--root", linked_dir, "--root", linked_file,
                "--db", db, "--ollama", server.url,
            ])
            self.assertEqual(code, 1, out + err)
            self.assertIn("None of the configured roots exist", err)
            self.assertNotIn("Traceback", err)
            self.assertFalse(os.path.exists(db))
            self.assertEqual(server.embed_calls, 0)

            code, out, err = run_cli([
                "index", "--root", linked_dir, "--root", linked_file,
                "--root", allowed, "--db", db, "--ollama", server.url,
            ])
            self.assertEqual(code, 0, out + err)
            self.assertIn("Files found: 1", out)
            self.assertIn("Indexed: 1", out)
            self.assertIn("skipping", err)
            self.assertEqual(server.embed_calls, 1)
            self.assertTrue(all(marker not in text for text in server.inputs))
            con = sqlite3.connect(db)
            try:
                self.assertEqual(
                    con.execute("SELECT path FROM files").fetchall(),
                    [(os.path.abspath(allowed),)],
                )
                self.assertTrue(all(
                    marker not in row[0] for row in con.execute("SELECT text FROM chunks")
                ))
            finally:
                con.close()

    def test_link_replacing_real_root_preserves_unscanned_cache(self):
        old = os.path.abspath(self.write("archive/original.md", "# Original\n\npreviously indexed material\n"))
        active = os.path.abspath(self.write("active/current.md", "# Active\n\ncurrent note material\n"))
        archive = self.path("archive")
        active_root = self.path("active")
        outside = self.path("outside")
        marker = "SYNTHETIC_LINK_TARGET_NOT_FOR_INDEXING"
        self.write("outside/secret.md", "# Secret\n\n{}\n".format(marker))
        db = self._db()

        with FakeOllama() as server:
            args = ["--db", db, "--ollama", server.url]
            code, out, err = run_cli([
                "index", "--root", archive, "--root", active_root, *args,
            ])
            self.assertEqual(code, 0, out + err)
            self.assertEqual(get_stats(db)["files"], 2)
            os.rename(archive, self.path("old-archive"))
            try:
                os.symlink(outside, archive, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest("symlinks are not available here: {}".format(exc))
            server.reset()

            code, out, err = run_cli([
                "index", "--root", archive, "--root", active_root, *args,
            ])
            self.assertEqual(code, 0, out + err)
            self.assertIn("Retained 1 cached file", err)
            self.assertIn("Removed: 0", out)
            self.assertEqual(server.embed_calls, 0)
            con = sqlite3.connect(db)
            try:
                self.assertEqual({row[0] for row in con.execute("SELECT path FROM files")}, {old, active})
                self.assertTrue(all(
                    marker not in row[0] for row in con.execute("SELECT text FROM chunks")
                ))
            finally:
                con.close()

            # Omitting the linked root is still the documented way to remove
            # a previous root's cache intentionally, without chasing its target.
            code, out, err = run_cli(["index", "--root", active_root, *args])
            self.assertEqual(code, 0, out + err)
            self.assertIn("Removed: 1", out)
            self.assertEqual(get_stats(db)["files"], 1)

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
