"""Rough token-savings accounting: parser, estimate and JSONL aggregation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from npu_rag_mcp import usage


class UsageTests(unittest.TestCase):
    def test_estimate_tokens_rounds_up(self) -> None:
        self.assertEqual(usage.estimate_tokens(0), 0)
        self.assertEqual(usage.estimate_tokens(1), 1)
        self.assertEqual(usage.estimate_tokens(4), 1)
        self.assertEqual(usage.estimate_tokens(5), 2)
        self.assertEqual(usage.estimate_tokens(4000), 1000)

    def test_search_baseline_counts_unique_files_and_labels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            main = base / "main"
            other = base / "other"
            (main / "src").mkdir(parents=True)
            (other / "docs").mkdir(parents=True)
            a = main / "src" / "a.py"
            b = main / "src" / "b.py"
            c = other / "docs" / "c.md"
            a.write_text("a" * 100, encoding="utf-8")
            b.write_text("b" * 250, encoding="utf-8")
            c.write_text("c" * 400, encoding="utf-8")
            text = "\n".join(
                [
                    "rag_search ...",
                    "",
                    "1. src/a.py:1-10  score=0.90 (rr #1)",
                    "   snippet",
                    "2. [other] docs/c.md:2-4  score=0.80",
                    "   snippet",
                    "3. src/a.py:20-30  score=0.70",
                    "   snippet",
                ]
            )
            paths = usage.search_result_paths(text)
            self.assertEqual(
                paths,
                [
                    (None, "src/a.py"),
                    ("other", "docs/c.md"),
                    (None, "src/a.py"),
                ],
            )
            total = usage.search_baseline_chars(
                text, [main, other], current_workspace=main
            )
            self.assertEqual(total, 100 + 400)

            # Same root layout, explicit label resolves extra workspace.
            total2 = usage.search_baseline_chars(
                "\n".join(
                    [
                        "1. [other] docs/c.md:1-2  score=1.0",
                        "2. [other] docs/c.md:5-6  score=0.9",
                    ]
                ),
                [main, other],
            )
            self.assertEqual(total2, 400)

    def test_call_chars_fallback_and_non_search_neutral(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            f = root / "x.py"
            f.write_text("x" * 80, encoding="utf-8")
            out = "1. x.py:1-2  score=0.5\n   body"
            out_chars, base = usage.call_chars("rag_search", out, root)
            self.assertEqual(out_chars, len(out))
            self.assertEqual(base, 80)
            # No parseable result headers: baseline equals output (neutral).
            out_chars, base = usage.call_chars("rag_search", "no results", root)
            self.assertEqual(out_chars, len("no results"))
            self.assertEqual(base, out_chars)
            # Other tools are neutral.
            out_chars, base = usage.call_chars("rag_read", "x" * 123, root)
            self.assertEqual((out_chars, base), (123, 123))

    def test_record_aggregate_filter_and_corrupt_lines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mcp_usage.jsonl"
            self.assertTrue(
                usage.record_usage(
                    "ws1", "rag_search", 400, 4000, path=path, ts=100.0
                )
            )
            self.assertTrue(
                usage.record_usage(
                    "ws1", "rag_read", 200, 200, path=path, ts=110.0
                )
            )
            self.assertTrue(
                usage.record_usage(
                    "ws2", "rag_search", 100, 10000, path=path, ts=120.0
                )
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.write("not json\n")
                fh.write('{"ws":"ws1","tool":"rag_search","out":40,"base":4}\n')
            st = usage.aggregate_usage(path=path, ws_key="ws1")
            self.assertEqual(st["calls"], 3)
            self.assertEqual(st["searches"], 2)
            self.assertEqual(st["mcp_chars"], 640)
            self.assertEqual(st["baseline_chars"], 4204)
            self.assertEqual(st["mcp_tokens"], 160)
            self.assertEqual(st["baseline_tokens"], 1051)
            self.assertEqual(st["saved_tokens"], 891)
            self.assertAlmostEqual(st["saved_pct"], round(89100 / 1051, 1))
            self.assertEqual(st["tools"], {"rag_search": 2, "rag_read": 1})
            self.assertEqual(st["since"], 100.0)
            self.assertEqual(st["last"], 110.0)
            all_st = usage.aggregate_usage(path=path)
            self.assertEqual(all_st["calls"], 4)
            empty = usage.aggregate_usage(
                path=Path(td) / "missing.jsonl", ws_key="ws1"
            )
            self.assertEqual(empty["calls"], 0)
            self.assertIsNone(empty["saved_pct"])


if __name__ == "__main__":
    unittest.main()
