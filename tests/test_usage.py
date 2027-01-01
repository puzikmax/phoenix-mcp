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
                    "ws1", "rag_search", 400, 4000,
                    files=[("fa", 3000), ("fb", 1000)],
                    path=path, ts=100.0,
                )
            )
            self.assertTrue(
                usage.record_usage(
                    "ws1", "rag_read", 200, 200, path=path, ts=110.0
                )
            )
            self.assertTrue(
                usage.record_usage(
                    "ws2", "rag_search", 100, 10000,
                    files=[("fc", 10000)],
                    path=path, ts=120.0,
                )
            )
            with path.open("a", encoding="utf-8") as fh:
                fh.write("not json\n")
                # Legacy record without a file list: counted neutral.
                fh.write('{"ws":"ws1","tool":"rag_search","out":40,"base":400}\n')
            st = usage.aggregate_usage(path=path, ws_key="ws1")
            self.assertEqual(st["calls"], 3)
            self.assertEqual(st["searches"], 2)
            self.assertEqual(st["unique_files"], 2)
            self.assertEqual(st["mcp_chars"], 640)
            # Upper = files 4000 + neutral (rag_read 200 + legacy 40).
            self.assertEqual(st["baseline_chars"], 4240)
            # Low = top-1 file fa 3000 + neutral 240.
            self.assertEqual(st["low_baseline_chars"], 3240)
            self.assertEqual(st["mcp_tokens"], 160)
            self.assertEqual(st["baseline_tokens"], 1060)
            self.assertEqual(st["saved_tokens"], 900)
            self.assertEqual(st["low_baseline_tokens"], 810)
            self.assertEqual(st["low_saved_tokens"], 650)
            self.assertAlmostEqual(st["saved_pct"], round(90000 / 1060, 1))
            self.assertEqual(st["legacy_calls"], 1)
            self.assertEqual(st["tools"], {"rag_search": 2, "rag_read": 1})
            self.assertEqual(st["since"], 100.0)
            self.assertEqual(st["last"], 110.0)
            all_st = usage.aggregate_usage(path=path)
            self.assertEqual(all_st["calls"], 4)
            self.assertEqual(all_st["unique_files"], 3)
            empty = usage.aggregate_usage(
                path=Path(td) / "missing.jsonl", ws_key="ws1"
            )
            self.assertEqual(empty["calls"], 0)
            self.assertIsNone(empty["saved_pct"])

    def test_repeated_searches_dedupe_baseline_and_compute_low_bound(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            root = base / "ws"
            root.mkdir()
            a = root / "a.py"
            b = root / "b.py"
            a.write_text("a" * 3000, encoding="utf-8")
            b.write_text("b" * 1000, encoding="utf-8")
            text = "1. a.py:1-2  score=1.0\n2. b.py:1-2  score=0.9\n"
            out1, base1, files1 = usage.call_usage("rag_search", text, root)
            out2, base2, files2 = usage.call_usage("rag_search", text, root)
            self.assertEqual(base1, 4000)
            self.assertEqual(base2, 4000)
            self.assertEqual(len(files1), 2)
            path = base / "mcp_usage.jsonl"
            usage.record_usage("ws1", "rag_search", out1, base1, files=files1, path=path, ts=1.0)
            usage.record_usage("ws1", "rag_search", out2, base2, files=files2, path=path, ts=2.0)
            st = usage.aggregate_usage(path=path, ws_key="ws1")
            # Same files searched twice are read once, not twice.
            self.assertEqual(st["unique_files"], 2)
            self.assertEqual(st["baseline_chars"], 4000)
            self.assertEqual(st["low_baseline_chars"], 3000)
            self.assertEqual(st["mcp_chars"], out1 + out2)
            # Output of the second search still counts as MCP cost.
            self.assertEqual(
                st["saved_tokens"],
                usage.estimate_tokens(4000) - usage.estimate_tokens(out1 + out2),
            )
            self.assertEqual(
                st["low_saved_tokens"],
                usage.estimate_tokens(3000) - usage.estimate_tokens(out1 + out2),
            )

    def test_format_stats_report(self) -> None:
        empty = usage.aggregate_usage(path=Path("missing.jsonl"))
        text = usage.format_stats_report(
            empty, workspace="C:/ws", log_path=Path("missing.jsonl")
        )
        self.assertIn("rag_stats:", text)
        self.assertIn("scope: workspace C:/ws", text)
        self.assertIn("empty/missing", text)
        self.assertIn("no tool calls recorded", text)

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "mcp_usage.jsonl"
            usage.record_usage(
                "ws1", "rag_search", 400, 4000,
                files=[("fa", 3000), ("fb", 1000)],
                path=path, ts=100.0,
            )
            usage.record_usage("ws1", "rag_read", 200, 200, path=path, ts=160.0)
            usage.record_usage(
                "ws2", "rag_search", 100, 10000,
                files=[("fc", 10000)],
                path=path, ts=170.0,
            )
            st = usage.aggregate_usage(path=path, ws_key="ws1")
            text = usage.format_stats_report(
                st, workspace="C:/ws", log_path=path
            )
            self.assertIn("calls: 2 · searches: 1", text)
            self.assertIn(
                "tokens: mcp=~150 (600 chars) vs baseline=~800..~1050 (3200..4200 chars)",
                text,
            )
            self.assertIn("saved: ~650..~900 tokens (81.2%..85.7%)", text)
            self.assertIn("(1m 0s)", text)
            self.assertIn("tools: rag_read=1, rag_search=1", text)

            all_st = usage.aggregate_usage(path=path)
            text_all = usage.format_stats_report(
                all_st, workspace="C:/ws", all_workspaces=True, log_path=path
            )
            self.assertIn("scope: all workspaces", text_all)
            self.assertIn("calls: 3 · searches: 2", text_all)

            # Negative savings are reported as overhead.
            neg = dict(
                st, saved_tokens=-50, saved_pct=-4.8,
                low_saved_tokens=-50, low_saved_pct=-4.8,
            )
            text_neg = usage.format_stats_report(neg, workspace="C:/ws")
            self.assertIn("overhead: ~50 tokens (-4.8%)", text_neg)


if __name__ == "__main__":
    unittest.main()
