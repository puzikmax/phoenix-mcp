from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from _helpers import ROOT  # noqa: F401 - inserts server/ into sys.path

import tokenizer_helper
from npu_rag_mcp import config
from npu_rag_mcp.engine_client import EngineClient


class _FakeTokenizer:
    def __init__(self) -> None:
        self.bodies: list[str] = []

    def encode(self, text):
        return SimpleNamespace(ids=list(range(100, 100 + len(text))))

    def encode_batch(self, bodies):
        self.bodies.extend(bodies)
        return [SimpleNamespace(ids=list(range(100, 100 + len(b)))) for b in bodies]


class RerankTemplateHelperTests(unittest.TestCase):
    def _helper(self):
        helper = tokenizer_helper.Helper()
        tok = _FakeTokenizer()
        prefix = list(range(1, 40))  # 39 fixed tokens
        suffix = list(range(40, 49))  # 9 fixed tokens
        helper._rerank_models["M"] = (tok, prefix, suffix)
        return helper, tok, prefix, suffix

    def test_template_and_body_truncation(self) -> None:
        helper, tok, prefix, suffix = self._helper()
        resp = helper.encode_rerank(
            "M", 64, "do the task", "what?", ["document A", "document B"]
        )
        self.assertTrue(resp["ok"])
        self.assertEqual(resp["prefix_tokens"], 39)
        self.assertEqual(resp["suffix_tokens"], 9)
        self.assertEqual(resp["body_max_tokens"], 16)
        self.assertEqual(resp["max_tokens"], 64)
        self.assertEqual(len(resp["ids"]), 2)
        for seq in resp["ids"]:
            self.assertEqual(len(seq), 64)
            self.assertEqual(seq[:39], prefix)
            self.assertEqual(seq[-9:], suffix)
        self.assertEqual(
            tok.bodies[0],
            "<Instruct>: do the task\n<Query>: what?\n<Document>: document A",
        )
        self.assertEqual(
            tok.bodies[1],
            "<Instruct>: do the task\n<Query>: what?\n<Document>: document B",
        )
        self.assertEqual(resp["ids"][0][39:-9], list(range(100, 100 + 16)))

    def test_head_tail_truncation_keeps_prefix_and_document_tail(self) -> None:
        helper, _tok, prefix, suffix = self._helper()
        instruction, query = "i", "q"
        body_prefix = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        doc = "x" * 2000
        resp = helper.encode_rerank("M", 512, instruction, query, [doc])
        seq = resp["ids"][0]
        body_ids = seq[len(prefix):-len(suffix)]
        self.assertEqual(resp["body_max_tokens"], 464)
        self.assertEqual(len(body_ids), 464)
        self.assertEqual(seq[:39], prefix)
        self.assertEqual(seq[-9:], suffix)
        pl = len(body_prefix)
        sep_ids = list(range(100, 100 + len("\n...\n")))
        full_ids = list(range(100, 100 + pl + len(doc)))
        budget = 464 - pl - len(sep_ids)
        head_n = int(budget * 0.7)
        tail_n = budget - head_n
        expected = (
            full_ids[:pl]
            + full_ids[pl:pl + head_n]
            + sep_ids
            + full_ids[-tail_n:]
        )
        self.assertEqual(body_ids, expected)
        self.assertNotEqual(body_ids, full_ids[:464])
        self.assertEqual(body_ids[-tail_n:], full_ids[-tail_n:])

    def test_head_tail_bucket_trim_preserves_document_tail(self) -> None:
        helper, _tok, prefix, suffix = self._helper()
        instruction, query = "i", "q"
        body_prefix = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "
        body_len = 257 - len(prefix) - len(suffix)
        doc = "x" * (body_len - len(body_prefix))
        resp = helper.encode_rerank(
            "M", 512, instruction, query, [doc], bucket_tokens=256, bucket_slack=32
        )
        self.assertEqual(resp["bucket_trimmed"], 1)
        self.assertEqual(resp["lengths"], [256])
        body_ids = resp["ids"][0][len(prefix):-len(suffix)]
        self.assertEqual(len(body_ids), 256 - len(prefix) - len(suffix))
        # The final token of the original chunk survives at the body end.
        self.assertEqual(body_ids[-1], 100 + body_len - 1)

    def test_bucket_pack_trims_257_288_to_256(self) -> None:
        helper, _tok, prefix, suffix = self._helper()
        instruction, query = "i", "q"
        body_prefix = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: "

        def doc_for_total(total: int) -> str:
            body_len = total - len(prefix) - len(suffix)
            return "x" * (body_len - len(body_prefix))

        totals = [256, 257, 288, 289, 512]
        docs = [doc_for_total(t) for t in totals]
        resp = helper.encode_rerank(
            "M", 512, instruction, query, docs, bucket_tokens=256, bucket_slack=32
        )
        self.assertTrue(resp["ok"])
        # 257..288 are trimmed to exactly 256; <=256 and >288 keep their length.
        self.assertEqual(resp["lengths"], [256, 256, 256, 289, 512])
        self.assertEqual(resp["bucket_trimmed"], 2)
        for seq in resp["ids"]:
            self.assertEqual(seq[:39], prefix)
            self.assertEqual(seq[-9:], suffix)
        # The fixed instruction/query prefix is never cut away.
        long_query = "q" * 200
        long_prefix = f"<Instruct>: {instruction}\n<Query>: {long_query}\n<Document>: "
        doc = "x" * max(1, (288 - len(prefix) - len(suffix)) - len(long_prefix))
        resp2 = helper.encode_rerank(
            "M", 512, instruction, long_query, [doc], bucket_tokens=256, bucket_slack=32
        )
        self.assertEqual(resp2["bucket_trimmed"], 0)
        self.assertGreater(len(resp2["ids"][0]), 256)
        # No slack -> no trimming.
        resp3 = helper.encode_rerank(
            "M", 512, instruction, query, [docs[1]], bucket_tokens=256, bucket_slack=0
        )
        self.assertEqual(resp3["lengths"], [257])
        self.assertEqual(resp3["bucket_trimmed"], 0)

    def test_minimal_budget_and_errors(self) -> None:
        helper, _tok, _prefix, _suffix = self._helper()
        ok = helper.encode_rerank("M", 49, None, "q", ["d"])
        self.assertEqual(ok["body_max_tokens"], 1)
        self.assertEqual(len(ok["ids"][0]), 49)
        with self.assertRaises(ValueError):
            helper.encode_rerank("M", 48, "i", "q", ["d"])
        empty = helper.encode_rerank("M", 512, "i", "q", [])
        self.assertEqual(empty["ids"], [])
        self.assertEqual(empty["body_max_tokens"], 464)
        with self.assertRaises(ValueError):
            helper.encode_rerank("M", 512, "i", "q", "not-a-list")
        with self.assertRaises(ValueError):
            helper.encode_rerank("M", 512, "i", None, ["d"])


class ModelSeparationTests(unittest.TestCase):
    def test_reranker_never_selectable_as_embedding(self) -> None:
        self.assertIn("qwen3-embedding-0.6b", config.MODEL_SPECS)
        self.assertNotIn("qwen3-reranker-0.6b", config.MODEL_SPECS)
        for raw in (
            "qwen3-reranker-0.6b",
            "qwen3-reranker",
            "Qwen3-Reranker-0.6B",
            "qwen3reranker",
        ):
            self.assertIsNone(config.resolve_model_key(raw), raw)
            self.assertIsNone(config.model_spec(raw), raw)
            self.assertIsNotNone(config.reranker_model_spec(raw), raw)
        for raw in (
            "qwen3-embedding-0.6b",
            "Qwen3-Embedding-0.6B",
            "e5-small",
            "multilingual-e5-small",
        ):
            self.assertIsNone(config.resolve_reranker_key(raw), raw)
            self.assertIsNone(config.reranker_model_spec(raw), raw)
            self.assertIsNotNone(config.model_spec(raw), raw)

    def test_reranker_defaults(self) -> None:
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "1"}):
            os.environ.pop("NPU_RAG_RERANKER_DIR", None)
            self.assertEqual(config.reranker_model_key(), "qwen3-reranker-0.6b")
            self.assertEqual(config.reranker_model_name(), "Qwen3-Reranker-0.6B")
            self.assertEqual(config.rerank_top(), 20)
            self.assertEqual(config.rerank_max_tokens(), 512)
            self.assertEqual(config.rerank_instruction(), config.RERANK_DEFAULT_INSTRUCTION)
            self.assertEqual(
                config.reranker_dir(),
                config.REPO_ROOT / "models" / "Qwen3-Reranker-0.6B",
            )


class EngineStartCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = EngineClient("http://127.0.0.1:17653")
        self.spec = config.MODEL_SPECS["e5-small"]
        self.exe = Path("C:/fake/npu-encoder.exe")
        self.kernels = Path("C:/fake/kernels")
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.rdir = Path(self._tmp.name) / "reranker"
        self.rdir.mkdir()

    def test_reranker_enabled_with_existing_dir(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANKER_DIR": str(self.rdir)},
        ):
            cmd = self.client.build_start_command(
                self.spec, exe=self.exe, kernels_dir=self.kernels
            )
        self.assertIn("--reranker-dir", cmd)
        self.assertEqual(cmd[cmd.index("--reranker-dir") + 1], str(self.rdir))
        self.assertNotIn("--no-reranker", cmd)
        self.assertEqual(
            cmd[cmd.index("--model-dir") + 1],
            str(config.REPO_ROOT / str(self.spec["dir"])),
        )

    def test_reranker_disabled_and_missing_dir(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "0", "NPU_RAG_RERANKER_DIR": str(self.rdir)},
        ):
            cmd = self.client.build_start_command(
                self.spec, exe=self.exe, kernels_dir=self.kernels
            )
        self.assertEqual(cmd[-1], "--no-reranker")
        self.assertNotIn("--reranker-dir", cmd)

        missing = self.rdir / "missing"
        with mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANKER_DIR": str(missing)},
        ):
            cmd2 = self.client.build_start_command(
                self.spec, exe=self.exe, kernels_dir=self.kernels
            )
        self.assertEqual(cmd2[-1], "--no-reranker")
        self.assertNotIn("--reranker-dir", cmd2)

    def test_explicit_overrides(self) -> None:
        with mock.patch.dict(os.environ, {"NPU_RAG_RERANK": "0"}):
            cmd = self.client.build_start_command(
                self.spec,
                exe=self.exe,
                kernels_dir=self.kernels,
                with_reranker=True,
                reranker_dir=self.rdir,
            )
        self.assertIn("--reranker-dir", cmd)
        self.assertNotIn("--no-reranker", cmd)
        with mock.patch.dict(
            os.environ,
            {"NPU_RAG_RERANK": "1", "NPU_RAG_RERANKER_DIR": str(self.rdir)},
        ):
            cmd2 = self.client.build_start_command(
                self.spec,
                exe=self.exe,
                kernels_dir=self.kernels,
                with_reranker=False,
            )
        self.assertEqual(cmd2[-1], "--no-reranker")


if __name__ == "__main__":
    unittest.main()
