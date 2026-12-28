"""Vector sidecar binary format + fp16 packing (stdlib only).

Sidecar layout (little-endian, matches engine/src/search.cpp):
  offset  0: magic b"NPUVEC1\\0" (8 bytes)
  offset  8: uint32 version = 1
  offset 12: uint32 dim
  offset 16: uint32 count
  offset 20: uint32 flags = 0
  offset 24: uint64 reserved = 0
  offset 32: fp16 vectors[count * dim] row-major (L2-normalized)
  then:      int64 chunk_ids[count]

Rows are written sorted by chunk id so the file is deterministic for a given
vector table. Writes are atomic (temp file + os.replace) so the daemon can
mmap a consistent snapshot while indexing updates vectors in the background.
"""

from __future__ import annotations

import os
import struct
import threading
import time
from pathlib import Path
from typing import Iterable, Sequence

MAGIC = b"NPUVEC1\0"
VERSION = 1
HEADER_SIZE = 32
_HEADER = struct.Struct("<8sIIIIQ")


def pack_fp16(vec: Sequence[float]) -> bytes:
    """Packs a float vector into IEEE 754 binary16 bytes (little-endian)."""
    n = len(vec)
    return struct.pack(f"<{n}e", *vec)


def unpack_fp16(blob: bytes) -> tuple[float, ...]:
    """Test helper: decodes fp16 bytes back into floats."""
    n = len(blob) // 2
    return struct.unpack(f"<{n}e", blob)


def sidecar_size(count: int, dim: int) -> int:
    return HEADER_SIZE + count * dim * 2 + count * 8


def write_sidecar(
    path: str | Path,
    dim: int,
    rows: Iterable[tuple[int, bytes]],
) -> int:
    """Atomically writes the sidecar; rows = (chunk_id, fp16 bytes of len dim*2).

    Returns the number of vectors written.
    """
    if dim <= 0:
        raise ValueError("dim must be positive")
    ordered = sorted(((int(cid), blob) for cid, blob in rows), key=lambda r: r[0])
    need = dim * 2
    for cid, blob in ordered:
        if len(blob) != need:
            raise ValueError(f"vector {cid}: expected {need} bytes, got {len(blob)}")
    count = len(ordered)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f"{p.name}.tmp.{os.getpid()}.{threading.get_ident()}")
    try:
        with open(tmp, "wb") as f:
            f.write(_HEADER.pack(MAGIC, VERSION, dim, count, 0, 0))
            for _, blob in ordered:
                f.write(blob)
            if count:
                f.write(struct.pack(f"<{count}q", *(cid for cid, _ in ordered)))
            f.flush()
            os.fsync(f.fileno())
        # On Windows the daemon may briefly hold the old file mapped during a
        # search; retry the atomic replace a few times if it reports sharing.
        for attempt in range(20):
            try:
                os.replace(tmp, p)
                break
            except PermissionError:
                if attempt == 19:
                    raise
                time.sleep(0.02)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
    return count


def read_sidecar_header(path: str | Path) -> dict[str, int]:
    """Test/status helper: reads and validates the sidecar header."""
    with open(path, "rb") as f:
        head = f.read(HEADER_SIZE)
    if len(head) < HEADER_SIZE:
        raise ValueError("sidecar too small")
    magic, version, dim, count, flags, reserved = _HEADER.unpack(head)
    if magic != MAGIC:
        raise ValueError("bad sidecar magic")
    if version != VERSION:
        raise ValueError(f"unsupported sidecar version {version}")
    if flags != 0 or reserved != 0:
        raise ValueError("unsupported sidecar flags/reserved fields")
    size = os.path.getsize(path)
    expected = sidecar_size(count, dim)
    if size != expected:
        raise ValueError(f"sidecar size {size} != expected {expected}")
    return {"version": version, "dim": dim, "count": count, "flags": flags, "reserved": reserved}


def read_sidecar_ids(path: str | Path) -> list[int]:
    """Test helper: returns chunk ids stored in the sidecar."""
    hdr = read_sidecar_header(path)
    off = HEADER_SIZE + hdr["count"] * hdr["dim"] * 2
    with open(path, "rb") as f:
        f.seek(off)
        data = f.read(hdr["count"] * 8)
    if hdr["count"] == 0:
        return []
    return list(struct.unpack(f"<{hdr['count']}q", data))


def read_sidecar(path: str | Path) -> tuple[int, dict[int, bytes]]:
    """Reads the whole sidecar: (dim, {chunk_id: fp16 bytes})."""
    hdr = read_sidecar_header(path)
    dim, count = hdr["dim"], hdr["count"]
    with open(path, "rb") as f:
        f.seek(HEADER_SIZE)
        vec_blob = f.read(count * dim * 2)
        ids_blob = f.read(count * 8)
    if len(ids_blob) != count * 8:
        raise ValueError("sidecar truncated id table")
    ids = struct.unpack(f"<{count}q", ids_blob) if count else ()
    row_bytes = dim * 2
    rows: dict[int, bytes] = {}
    for i, cid in enumerate(ids):
        rows[int(cid)] = vec_blob[i * row_bytes : (i + 1) * row_bytes]
    return dim, rows
