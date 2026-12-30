from __future__ import annotations

import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "engine" / "tools"

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional dev dependency
    np = None

if np is not None:
    sys.path.insert(0, str(TOOLS))
    import calibrate_qwen3 as sq


@unittest.skipUnless(np is not None, "numpy is required for calibration format tests")
class SmoothQuantFormatTests(unittest.TestCase):
    def test_bf16_roundtrip(self) -> None:
        vals = np.array([1.0, -2.0, 0.5, 3.1415927, 1e-4, 128.0], dtype=np.float32)
        bits = sq.f32_to_bf16_bits(vals)
        self.assertEqual(int(bits[0]), 0x3F80)
        self.assertEqual(int(bits[1]), 0xC000)
        back = sq.bf16_bits_to_f32(bits)
        for a, b in zip(vals.tolist(), back.tolist()):
            self.assertAlmostEqual(a, b, delta=max(abs(a) * 0.004, 1e-6))

    def test_file_layout(self) -> None:
        ref = SimpleNamespace(layers_n=2, hidden=3, q_dim=2, ffn=4)
        scales = {
            "qkv": np.arange(1, 7, dtype=np.float32).reshape(2, 3) * 0.25,
            "o": np.arange(1, 5, dtype=np.float32).reshape(2, 2) * 0.5,
            "gateup": np.arange(1, 7, dtype=np.float32).reshape(2, 3) * 1.5,
            "down": np.arange(1, 9, dtype=np.float32).reshape(2, 4) * 2.0,
        }
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "smoothquant.bin"
            sq.write_smoothquant(out, ref, scales)
            raw = out.read_bytes()
        self.assertEqual(len(raw), 32 + 2 * (3 + 2 + 3 + 4) * 2)
        self.assertEqual(raw[:8], b"NPUSQ1\x00\x00")
        version, layers, hidden, q_dim, ffn, resv = struct.unpack("<IIIIII", raw[8:32])
        self.assertEqual((version, layers, hidden, q_dim, ffn, resv),
                         (1, 2, 3, 2, 4, 0))
        # Values follow layer-major order: qkv, o, gateup, down.
        off = 32
        for layer in range(2):
            for key, n in (("qkv", 3), ("o", 2), ("gateup", 3), ("down", 4)):
                chunk = raw[off:off + n * 2]
                off += n * 2
                got = sq.bf16_bits_to_f32(
                    np.frombuffer(chunk, dtype="<u2")
                )
                want = scales[key][layer]
                for a, b in zip(want.tolist(), got.tolist()):
                    self.assertAlmostEqual(a, b, delta=max(abs(a) * 0.004, 1e-6))
        self.assertEqual(off, len(raw))


if __name__ == "__main__":
    unittest.main()
