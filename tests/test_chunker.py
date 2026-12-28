from __future__ import annotations

import unittest

from _helpers import ROOT, SERVER_DIR  # noqa: F401  (sys.path bootstrap)

from npu_rag_mcp.chunker import Chunk, chunk_text, extract_terms, language_for, normalize_text


class NormalizeTests(unittest.TestCase):
    def test_camel_case_split(self) -> None:
        out = normalize_text("getValue loadModelConfig HTTPResponse")
        self.assertIn("get Value", out)
        self.assertIn("load Model Config", out)
        self.assertIn("HTTP Response", out)

    def test_extract_terms(self) -> None:
        terms = extract_terms("How to loadModel with get_value? load_value registry")
        self.assertEqual(
            terms,
            ["how", "to", "load", "model", "with", "get", "value", "registry"],
        )

    def test_extract_terms_dedupes(self) -> None:
        self.assertEqual(extract_terms("kernel kernel KERNEL kernel"), ["kernel"])

    def test_language_for(self) -> None:
        self.assertEqual(language_for("src/x.cpp"), "cpp")
        self.assertEqual(language_for("README.md"), "markdown")
        self.assertEqual(language_for("Dockerfile"), "dockerfile")
        self.assertEqual(language_for("Makefile"), "makefile")
        self.assertEqual(language_for("weird.unknownext"), "text")


class ChunkTextTests(unittest.TestCase):
    def test_empty_and_blank(self) -> None:
        self.assertEqual(chunk_text(""), [])
        self.assertEqual(chunk_text("\n\n  \n"), [])

    def test_short_text_single_chunk(self) -> None:
        chunks = chunk_text("line1\nline2\nline3", "text")
        self.assertEqual(len(chunks), 1)
        c = chunks[0]
        self.assertEqual((c.start_line, c.end_line), (1, 3))
        self.assertEqual(c.content, "line1\nline2\nline3")

    def test_windows_crlf(self) -> None:
        chunks = chunk_text("a\r\nb\r\nc\r\n", "text")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].content.splitlines(), ["a", "b", "c"])

    def test_long_text_overlap_and_coverage(self) -> None:
        lines = [f"line {i}" for i in range(1, 501)]
        chunks = chunk_text("\n".join(lines), "text", max_lines=80, overlap=15)
        self.assertGreater(len(chunks), 3)
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[-1].end_line, 500)
        for prev, nxt in zip(chunks, chunks[1:]):
            self.assertEqual(prev.end_line - nxt.start_line + 1, 15 + 1 - 1)  # 15 shared lines
            self.assertLess(prev.start_line, nxt.start_line)
        for c in chunks:
            self.assertLessEqual(c.end_line - c.start_line + 1, 80)
            self.assertEqual(len(c.content.splitlines()), c.end_line - c.start_line + 1)
        # Coverage: no gaps.
        covered = set()
        for c in chunks:
            covered.update(range(c.start_line, c.end_line + 1))
        self.assertEqual(covered, set(range(1, 501)))

    def test_smart_break_on_blank_or_symbol(self) -> None:
        body = []
        for fn in range(6):
            body.append(f"def func_{fn}(x):")
            for i in range(12):
                body.append(f"    v{i} = x + {i}")
            body.append("")
        chunks = chunk_text("\n".join(body), "python", max_lines=30, overlap=5)
        # The first chunk starts at a function boundary, so it ends right before the blank line
        # that precedes the next function (i.e. after the complete body of function #2).
        self.assertEqual(chunks[0].end_line, 28)  # ends at the def boundary (+ trailing blank line)
        self.assertEqual(chunks[0].content.splitlines()[-1], "    v11 = x + 11")
        # Every chunk respects the window and the last one reaches the end of the text.
        for c in chunks:
            self.assertLessEqual(c.end_line - c.start_line + 1, 30)
        self.assertGreaterEqual(chunks[-1].end_line, len(body) - 1)  # trailing blank line may be omitted

    def test_symbol_assigned(self) -> None:
        text = "\n".join(
            [
                "import os",
                "",
                "class ModelLoader:",
                "    def load(self, path):",
                "        return path",
                "",
                "def compute_budget(x):",
                "    return x * 2",
            ]
            + [f"# trailing comment {i}" for i in range(100)]
        )
        chunks = chunk_text(text, "python", max_lines=40, overlap=5)
        self.assertTrue(any("def compute_budget" in c.symbol for c in chunks))
        # The first chunk has no definition before its start, so it picks the first symbol inside.
        self.assertIn("class ModelLoader", chunks[0].symbol)

    def test_markdown_heading_symbol(self) -> None:
        text = "# Title\nintro\n\n## Section A\ntext\n"
        chunks = chunk_text(text, "markdown")
        self.assertEqual(chunks[0].symbol, "Title")

    def test_tiny_tail_merged(self) -> None:
        lines = [f"l{i}" for i in range(1, 86)]  # 80 + 5 tail
        chunks = chunk_text("\n".join(lines), "text", max_lines=80, overlap=15)
        self.assertEqual(chunks[-1].end_line, 85)
        self.assertLessEqual(len(chunks), 2)


if __name__ == "__main__":
    unittest.main()
