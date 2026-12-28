from __future__ import annotations

import math
import struct
import tempfile
import unittest
from pathlib import Path

from _helpers import ROOT  # noqa: F401  (adds server/ to sys.path)

from npu_rag_mcp.vectors import (
    HEADER_SIZE,
    MAGIC,
    VERSION,
    pack_fp16,
    read_sidecar,
    read_sidecar_header,
    read_sidecar_ids,
    sidecar_size,
    unpack_fp16,
    write_sidecar,
)


class VectorsTests(unittest.TestCase):
    def test_fp16_roundtrip(self) -> None:
        vals = [0.0, 1.0, -1.0, 0.5, -0.25, 1e-3, 0.333333]
        out = unpack_fp16(pack_fp16(vals))
        self.assertEqual(len(out), len(vals))
        for a, b in zip(vals, out):
            self.assertAlmostEqual(a, b, delta=2e-3)

    def test_sidecar_roundtrip_and_sorting(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vectors.bin"
            rows = [(20, pack_fp16([0.1, 0.2, 0.3])), (5, pack_fp16([0.9, 0.8, 0.7]))]
            count = write_sidecar(p, 3, rows)
            self.assertEqual(count, 2)
            self.assertEqual(p.stat().st_size, sidecar_size(2, 3))
            self.assertEqual(HEADER_SIZE, 32)
            hdr = read_sidecar_header(p)
            self.assertEqual(hdr["version"], VERSION)
            self.assertEqual(hdr["dim"], 3)
            self.assertEqual(hdr["count"], 2)
            self.assertEqual(hdr["flags"], 0)
            self.assertEqual(hdr["reserved"], 0)
            self.assertEqual(read_sidecar_ids(p), [5, 20])
            with open(p, "rb") as f:
                head = f.read(32)
            magic, version, dim, cnt, flags, reserved = struct.unpack("<8sIIIIQ", head)
            self.assertEqual(magic, MAGIC)
            self.assertEqual((version, dim, cnt, flags, reserved), (1, 3, 2, 0, 0))
            dim2, got = read_sidecar(p)
            self.assertEqual(dim2, 3)
            self.assertEqual(set(got), {5, 20})
            self.assertEqual(len(got[5]), 3 * 2)
            self.assertAlmostEqual(unpack_fp16(got[5])[0], 0.9, delta=2e-3)

    def test_empty_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.bin"
            self.assertEqual(write_sidecar(p, 4, []), 0)
            hdr = read_sidecar_header(p)
            self.assertEqual((hdr["dim"], hdr["count"]), (4, 0))
            self.assertEqual(read_sidecar_ids(p), [])
            dim, rows = read_sidecar(p)
            self.assertEqual((dim, rows), (4, {}))

    def test_rejects_bad_dim_and_truncated_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v.bin"
            with self.assertRaises(ValueError):
                write_sidecar(p, 0, [])
            with self.assertRaises(ValueError):
                write_sidecar(p, 3, [(1, b"\x00" * 4)])
            write_sidecar(p, 2, [(1, pack_fp16([1.0, 0.0]))])
            raw = p.read_bytes()
            p.write_bytes(raw[:-1])
            with self.assertRaises(ValueError):
                read_sidecar_header(p)
            p.write_bytes(b"BADMAGIC" + raw[8:])
            with self.assertRaises(ValueError):
                read_sidecar_header(p)


if __name__ == "__main__":
    unittest.main()
