"""Stage 3.2: diversity cap — at most DIVERSITY_MAX_PER_FILE chunks per file up front."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from _helpers import write

from npu_rag_mcp import config
from npu_rag_mcp.indexer import Indexer
from npu_rag_mcp.search import _apply_diversity, do_search
from npu_rag_mcp.store import Store


class DiversityTests(unittest.TestCase):
    def test_unit_cap_defers_excess_to_tail(self) -> None:
        results = [{"path": "a.py", "id": i} for i in range(5)] + [
            {"path": "b.py", "id": i} for i in range(5, 8)
        ]
        out = _apply_diversity(results, 3)
        # Head: 3 from a.py, then b.py; a.py excess deferred to the tail.
        self.assertEqual([r["path"] for r in out[:3]], ["a.py", "a.py", "a.py"])
        self.assertEqual([r["path"] for r in out[3:6]], ["b.py", "b.py", "b.py"])
        self.assertEqual([r["path"] for r in out[6:]], ["a.py", "a.py"])
        self.assertEqual(len(out), len(results))  # nothing dropped

    def test_unit_cap_zero_disables(self) -> None:
        results = [{"path": "a.py"} for _ in range(5)]
        self.assertEqual(_apply_diversity(results, 0), results)

    def test_unit_single_file_unchanged(self) -> None:
        results = [{"path": "a.py", "id": i} for i in range(4)]
        self.assertEqual(_apply_diversity(results, 3), results)


class DiversitySearchTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        # alpha.py: 10 long functions (~90 lines each) -> ~11 chunks, each
        # containing one "weight budget" match. Dominant file by chunk count.
        alpha = "".join(
            f"def alpha_{i}():\n"
            + "".join(f"    filler = {j}  # padding line {i}-{j}\n" for j in range(86))
            + f"    return 'weight budget {i}'\n\n"
            for i in range(10)
        )
        # beta.py: 3 tiny, term-dense chunks. BM25 length normalization +
        # term frequency keep them high in the ranking, so the cap has
        # something to interleave with the alpha excess.
        beta = "".join(
            f"def beta_{i}():\n"
            "    return 'weight budget weight budget weight budget weight budget'\n\n"
            for i in range(3)
        )
        write(self.root / "alpha.py", alpha)
        write(self.root / "beta.py", beta)
        self.db = Path(self._tmp.name) / "idx" / "index.sqlite"
        self.store = Store(self.db)
        self.indexer = Indexer(self.store, self.root)
        self.indexer.start()
        self.assertTrue(self.indexer.initial_ready.wait(10))

    def tearDown(self) -> None:
        self.indexer.stop()
        self.store.close()
        self._tmp.cleanup()

    @staticmethod
    def _paths(out: str) -> list[str]:
        return [
            line.split(" ")[1].split(":")[0]
            for line in out.splitlines()
            if line[:1].isdigit() and ".py:" in line
        ]

    def test_cap_reorders_without_dropping(self) -> None:
        old = config.DIVERSITY_MAX_PER_FILE
        try:
            config.DIVERSITY_MAX_PER_FILE = 0  # disable cap -> raw BM25 order
            raw = self._paths(
                do_search(self.store, self.indexer, "weight budget", k=8, mode="lexical")
            )
        finally:
            config.DIVERSITY_MAX_PER_FILE = old
        capped = self._paths(
            do_search(self.store, self.indexer, "weight budget", k=8, mode="lexical")
        )
        self.assertEqual(len(raw), 8, raw)
        self.assertEqual(len(capped), 8, capped)
        # Same multiset: the cap reorders, it never drops results.
        self.assertEqual(sorted(raw), sorted(capped))
        # Beta (short, term-dense chunks) makes it into the top-8.
        self.assertIn("beta.py", capped, capped)
        # The cap never increases alpha dominance in the head.
        self.assertLessEqual(
            capped[:5].count("alpha.py"), raw[:5].count("alpha.py")
        )


if __name__ == "__main__":
    unittest.main()