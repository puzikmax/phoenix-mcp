"""Stage 3.3: rag_read — full-file / line-range reads with containment + binary guards."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _helpers import write

from npu_rag_mcp import config
from npu_rag_mcp.mcp import RAGServer


class _ReadHarness:
    """Minimal stand-in: tool_read only needs `root` (no threads/DB)."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()


class ReadTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        write(
            self.root / "src" / "code.py",
            "def one():\n    return 1\n\ndef two():\n    return 2\n\ndef three():\n    return 3\n",
        )
        write(self.root / "empty.txt", "")
        self.h = _ReadHarness(self.root)
        self.read = RAGServer.tool_read

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_full_file(self) -> None:
        out = self.read(self.h, {"path": "src/code.py"})
        self.assertIn("src/code.py:1-8", out)
        self.assertIn("full file", out)
        self.assertIn("1: def one():", out)
        self.assertIn("8:     return 3", out)

    def test_line_range(self) -> None:
        out = self.read(self.h, {"path": "src/code.py", "start": 4, "end": 5})
        self.assertIn("src/code.py:4-5", out)
        self.assertIn("4: def two():", out)
        self.assertIn("5:     return 2", out)
        self.assertNotIn("def one():", out)
        self.assertIn("more line(s)", out)

    def test_range_clamped_to_eof(self) -> None:
        out = self.read(self.h, {"path": "src/code.py", "start": 8, "end": 999})
        self.assertIn("src/code.py:8-8", out)
        self.assertIn("8:     return 3", out)

    def test_empty_file(self) -> None:
        out = self.read(self.h, {"path": "empty.txt"})
        self.assertIn("(empty file)", out)

    def test_outside_workspace_refused(self) -> None:
        outside = self.root.parent / "outside.txt"
        write(outside, "secret\n")
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "../outside.txt"})
        self.assertIn("outside the workspace", str(ctx.exception))

    def test_absolute_outside_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(self.h, {"path": str(self.root.parent / "outside.txt")})

    def test_missing_file(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "nope.py"})
        self.assertIn("not a file", str(ctx.exception))

    def test_binary_refused(self) -> None:
        (self.root / "blob.bin").write_bytes(b"PK\x03\x04\x00garbage\x00more")
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "blob.bin"})
        self.assertIn("binary file", str(ctx.exception))

    def test_too_large_refused(self) -> None:
        big = self.root / "big.txt"
        big.write_bytes(b"x" * (config.READ_MAX_BYTES + 1))
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "big.txt"})
        self.assertIn("file too large", str(ctx.exception))

    def test_max_bytes_override_allows_large_file(self) -> None:
        # A file larger than the default limit but under an explicit override.
        big = self.root / "big2.txt"
        payload = b"y" * (config.READ_MAX_BYTES + 10)
        big.write_bytes(payload)
        with self.assertRaises(ValueError):
            self.read(self.h, {"path": "big2.txt"})  # default limit refuses
        # Override is capped at READ_MAX_BYTES, so it still refuses; but a
        # file just under the cap reads fine with an explicit max_bytes.
        ok = self.root / "ok.txt"
        ok.write_bytes(b"z" * (config.READ_MAX_BYTES - 1))
        out = self.read(self.h, {"path": "ok.txt", "max_bytes": config.READ_MAX_BYTES})
        self.assertIn("bytes", out)

    def test_range_read_from_file_over_limit(self) -> None:
        # The byte limit applies to the selected range, not to the whole file.
        big = self.root / "ranged.txt"
        big.write_text("".join(f"line {i}: {'x' * 40}\n" for i in range(1, 101)), encoding="utf-8")
        self.assertGreater(big.stat().st_size, config.READ_MIN_BYTES)
        out = self.read(self.h, {"path": "ranged.txt", "start": 1, "end": 2, "max_bytes": config.READ_MIN_BYTES})
        self.assertIn("ranged.txt:1-2", out)
        self.assertIn("1: line 1:", out)
        self.assertIn("2: line 2:", out)
        self.assertNotIn("line 3:", out)

    def test_range_too_large_refused(self) -> None:
        big = self.root / "range-big.txt"
        big.write_text("".join(f"row {i}: {'q' * 100}\n" for i in range(1, 50)), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "range-big.txt", "start": 2, "end": 49, "max_bytes": config.READ_MIN_BYTES})
        self.assertIn("range too large", str(ctx.exception))

    def test_full_file_over_limit_suggests_range(self) -> None:
        big = self.root / "full-big.txt"
        big.write_text("hello\n" * (config.READ_MIN_BYTES // 2), encoding="utf-8")
        with self.assertRaises(ValueError) as ctx:
            self.read(self.h, {"path": "full-big.txt", "max_bytes": config.READ_MIN_BYTES})
        msg = str(ctx.exception)
        self.assertIn("file too large", msg)
        self.assertIn("start/end", msg)

    def test_empty_path_refused(self) -> None:
        with self.assertRaises(ValueError):
            self.read(self.h, {"path": "   "})


if __name__ == "__main__":
    unittest.main()