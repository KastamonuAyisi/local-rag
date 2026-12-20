"""Tests for heading-aware chunking and text/binary helpers."""

import unittest

from local_rag.chunker import (
    Chunk,
    chunk_text,
    decode_bytes,
    embedding_text,
    heading_of,
    is_binary_bytes,
)


class ChunkerTests(unittest.TestCase):
    def test_heading_detection(self):
        self.assertEqual(heading_of("# Title"), "Title")
        self.assertEqual(heading_of("  ## Section Two ##  "), "Section Two")
        self.assertEqual(heading_of("###### Deep"), "Deep")
        self.assertEqual(heading_of("#hashtag"), "")
        self.assertEqual(heading_of("####### seven hashes"), "")
        self.assertEqual(heading_of("plain text"), "")
        self.assertEqual(len(heading_of("# " + "x" * 300)), 120)

    def test_headings_and_line_ranges(self):
        body_a = "\n".join("alpha line {:02d} with some extra words".format(i) for i in range(1, 41))
        body_b = "\n".join("beta line {:02d} with some extra words".format(i) for i in range(1, 41))
        text = "# First\n\n{}\n\n## Second\n\n{}\n".format(body_a, body_b)
        chunks = chunk_text(text)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0].heading, "First")
        self.assertEqual(chunks[0].start_line, 1)
        headings = {chunk.heading for chunk in chunks}
        self.assertEqual(headings, {"First", "Second"})
        # The first chunk starts a Second-section chunk only after the heading line.
        second_heading_line = next(
            i for i, line in enumerate(text.splitlines(), 1) if line == "## Second"
        )
        second_chunks = [c for c in chunks if c.heading == "Second"]
        self.assertTrue(second_chunks)
        self.assertGreaterEqual(second_chunks[0].start_line, second_heading_line)
        for chunk in chunks:
            self.assertIsInstance(chunk, Chunk)
            self.assertLessEqual(chunk.start_line, chunk.end_line)
            self.assertTrue(chunk.text.strip())

    def test_overlap_carries_trailing_lines(self):
        lines = ["line-{:03d} ".format(i) + "x" * 90 for i in range(1, 41)]
        chunks = chunk_text("\n".join(lines), chunk_chars=500, overlap_chars=120)
        self.assertGreaterEqual(len(chunks), 3)
        for previous, following in zip(chunks, chunks[1:]):
            prev_lines = previous.text.split("\n")
            next_lines = following.text.split("\n")
            # At least the last line of a full chunk is repeated at the start of the next.
            self.assertEqual(prev_lines[-1], next_lines[0])
            self.assertEqual(following.start_line, previous.end_line)
        # No chunk exceeds chunk_chars + overlap by much.
        for chunk in chunks:
            self.assertLessEqual(len(chunk.text), 500 + 120 + 5)

    def test_short_file_single_chunk(self):
        chunks = chunk_text("hello world")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], Chunk(1, 1, "", "hello world"))

    def test_empty_or_blank_text_has_no_chunks(self):
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("   \n\n\t\n"), [])

    def test_long_single_line_is_split(self):
        long_line = "y" * 3000
        text = "# Long\n" + long_line
        chunks = chunk_text(text)
        self.assertEqual(chunks[0].heading, "Long")
        long_chunks = [c for c in chunks if c.text.startswith("yyy")]
        self.assertEqual(len(long_chunks), 3)
        self.assertTrue(all(c.start_line == 2 and c.end_line == 2 for c in long_chunks))
        self.assertEqual([len(c.text) for c in long_chunks], [1400, 1400, 200])
        self.assertTrue(all(c.heading == "Long" for c in long_chunks))

    def test_no_trailing_overlap_only_chunk(self):
        # A file that ends exactly at a flush boundary must not emit an overlap-only chunk.
        lines = ["z" * 99 for _ in range(14)]  # 14 * 100 = 1400 chars -> one flush
        chunks = chunk_text("\n".join(lines))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 14)

    def test_embedding_text_prefixes_heading_and_caps_length(self):
        self.assertEqual(embedding_text("Title", "body"), "Title\nbody")
        self.assertEqual(embedding_text("", "body"), "body")
        self.assertEqual(len(embedding_text("H", "x" * 5000)), 2200)

    def test_binary_detection_and_decoding(self):
        self.assertTrue(is_binary_bytes(b"\x00\x01\x02hello"))
        self.assertTrue(is_binary_bytes(bytes(range(1, 9)) * 50))
        self.assertFalse(is_binary_bytes("normal metin çğıöşü".encode("utf-8")))
        self.assertFalse(is_binary_bytes(b""))
        self.assertEqual(decode_bytes(b"\xef\xbb\xbfhello \xff"), "hello \ufffd")


if __name__ == "__main__":
    unittest.main()
