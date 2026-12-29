#!/usr/bin/env python3
"""Single-PDI unified batched int8 GEMM for npu-rag-mcp encoder presets.

One xclbin (one worker PDI, one hw_context) serves all 12 GEMM modes
(4 projections x 3 M variants) of a preset:
  e5-small:              QKV(384,1152)  O(384,384)  UP(384,1536)  DOWN(1536,384)
  qwen3-embedding-0.6b:  QKV(1024,4096) O(2048,1024) GATEUP(1024,6144) DOWN(3072,1024)

MODE = variant*4 + shape:
  0..3   M=64
  4..7   M=256
  8..11  M=512

Per-mode runtime instruction streams (`.bin`) differ only in the host runtime
sequence (RTP control write + FIFO taps); the worker program is identical for
every MODE compile.

Worker (v2): dynamic plan via the RTP control buffer
`[n_tiles, n_blocks, K_div_k, BM]`. BM=1 for M=64 and BM=4 for M=256/512;
in the BM=4 branch the worker holds 4 M-tiles of A/C per N tile and reuses
each B token across them (half the B reads and B-DMA on M=256/512).
`n_blocks = M_div_m / BM` (1 for M=256, 2 for M=512).

N-tile ownership is interleaved across the 4 core rows of each column:
  (col, row, nt) -> prefix_tiles[col] + nt*ROWS_PER_COL + row,
where prefix_tiles[col] = sum_{c<col} ROWS_PER_COL * count[c] and count[c] is
the per-row tile count of column c. Columns may have different counts
(e5-small QKV: 3 tiles on column 0, 2 on columns 1..3) and inactive columns
(count 0, e5-small O/DOWN column 3). That keeps each row's four N tiles
adjacent in the B token (rank-4 tap -> 1 BD) and lets the joined C stream be
drained with a compact rank-5 tap.

Tile geometry fixed: m=64, k=64, n=32, 16 cores (4 cols x 4 rows), N-striped.
Same 6-buffer XRT ABI as gemm_i8_batched.py:
  0 opcode, 1 instr, 2 ninst, 3 A, 4 B, 5 C.

Compile-only (one MODE per invocation; all MODEs must yield the same xclbin):
  $env:NPU_RUNTIME='xrt'
  python gemm_i8_unified.py --preset e5-small -MODE 0 --dev npu \
      --xclbin-path=... --insts-path=...
"""

import argparse

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.dialects import arith
from aie.extras import types as T
from aie.extras.dialects.arith import constant
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    Buffer,
    CompileTime,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
    WorkerRuntimeBarrier,
)
from aie.iron.controlflow import if_, range_
from aie.iron.device import Tile
from aie.utils.hostruntime.argparse import add_compile_args, device_from_args

N_COLS = 4
ROWS_PER_COL = 4
N_CORES = N_COLS * ROWS_PER_COL

m = 64
k = 64
n = 32

# Max M-tile block held concurrently per core (depth of A/C endpoint buffers).
BM_MAX = 4

M_VARIANTS = (64, 256, 512)

PRESETS = {
    "e5-small": {
        "label": "multilingual-e5-small",
        "tag": "gemm_i8_e5u",
        "tmp": "_e5u_tmp",
        "shapes": (
            (384, 1152),  # fused QKV
            (384, 384),   # attention output
            (384, 1536),  # FFN up
            (1536, 384),  # FFN down
        ),
    },
    "qwen3-embedding-0.6b": {
        "label": "Qwen3-Embedding-0.6B",
        "tag": "gemm_i8_q3u",
        "tmp": "_q3u_tmp",
        "shapes": (
            (1024, 4096),  # fused QKV: 16*128 Q + 8*128 K + 8*128 V
            (2048, 1024),  # attention output projection
            (1024, 6144),  # fused gate + up (2 x 3072)
            (3072, 1024),  # FFN down (Qwen3: hidden 1024 -> FFN 3072)
        ),
    },
}


def mode_table(preset: str) -> list[tuple[int, int, int]]:
    """(M, K, N) for every MODE of a preset, in MODE order."""
    shapes = PRESETS[preset]["shapes"]
    return [(M, K, N) for M in M_VARIANTS for (K, N) in shapes]


def mode_geometry(preset: str, mode: int) -> dict:
    """Static per-mode tiling metadata (general N-striped distribution)."""
    M, K, N = mode_table(preset)[mode]
    assert M % m == 0 and K % k == 0 and N % n == 0
    N_div_n = N // n
    assert N_div_n >= 1
    tiles_base = N_div_n // N_CORES
    tiles_extra = N_div_n % N_CORES
    assert tiles_extra % ROWS_PER_COL == 0, (
        f"mode {mode}: N/n={N_div_n} leaves partial columns for extra tiles"
    )
    tile_ranges = []
    start = 0
    for core in range(N_CORES):
        count = tiles_base + (1 if core < tiles_extra else 0)
        tile_ranges.append((start, start + count))
        start += count
    assert start == N_div_n

    counts_by_col = {}
    active_cols = []
    for col in range(N_COLS):
        first = col * ROWS_PER_COL
        counts = [
            tile_ranges[first + row][1] - tile_ranges[first + row][0]
            for row in range(ROWS_PER_COL)
        ]
        assert len(set(counts)) == 1, "column rows must own equal tile counts"
        counts_by_col[col] = counts[0]
        if counts[0] > 0:
            active_cols.append(col)

    prefix_tiles = []
    acc = 0
    for col in range(N_COLS):
        prefix_tiles.append(acc)
        acc += ROWS_PER_COL * counts_by_col[col]
    assert acc == N_div_n

    M_div_m = M // m
    bm = 4 if M_div_m % 4 == 0 else (2 if M_div_m % 2 == 0 else 1)
    assert bm in (1, 4), f"unsupported BM={bm}"
    return {
        "M": M,
        "K": K,
        "N": N,
        "M_div_m": M_div_m,
        "BM": bm,
        "n_blocks": M_div_m // bm,
        "K_div_k": K // k,
        "tile_ranges": tile_ranges,
        "core_tile_counts": [hi - lo for lo, hi in tile_ranges],
        "counts_by_col": counts_by_col,
        "prefix_tiles": prefix_tiles,
        "active_cols": active_cols,
    }


GEOM = {
    preset: [mode_geometry(preset, mode) for mode in range(len(mode_table(preset)))]
    for preset in PRESETS
}


@iron.jit
def gemm_i8_unified(
    A: In,
    B: In,
    C: Out,
    *,
    PRESET: CompileTime[str],
    MODE: CompileTime[int],
):
    dtype_in = np.int8
    dtype_out = np.int32
    modes = mode_table(PRESET)
    assert 0 <= MODE < len(modes)

    matmul_kernel = kernels.mm(
        dim_m=m,
        dim_k=k,
        dim_n=n,
        input_dtype=dtype_in,
        output_dtype=dtype_out,
        b_col_maj=True,
    )
    zero_kernel = kernels.zero(m * n, dtype_out)
    dims = matmul_kernel.stream_dims

    A_ty = np.ndarray[(modes[MODE][0] * modes[MODE][1],), np.dtype[dtype_in]]
    B_ty = np.ndarray[(modes[MODE][1] * modes[MODE][2],), np.dtype[dtype_in]]
    C_ty = np.ndarray[(modes[MODE][0] * modes[MODE][2],), np.dtype[dtype_out]]

    a_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    b_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    b_l2_ty = np.ndarray[(ROWS_PER_COL * n * k,), np.dtype[dtype_in]]
    c_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    c_l2_ty = np.ndarray[(m * n * ROWS_PER_COL,), np.dtype[dtype_out]]
    # RTP control: [n_tiles, n_blocks, K_div_k, BM]; 8 int32 keeps 32 B alignment.
    ctrl_ty = np.ndarray[(8,), np.dtype[np.int32]]

    # ---- Device graph: fixed for all 4 columns x 4 rows, mode-independent ----
    a_fifos = {}
    a_mem = {}
    for col in range(N_COLS):
        of = ObjectFifo(a_ty, name=f"inA_col{col}")
        a_fifos[col] = of
        mem_a = of.cons().forward(
            name=f"memA_col{col}", to_stream=dims.A, tile=Tile(col, 1)
        )
        for row in range(ROWS_PER_COL):
            a_mem[col * ROWS_PER_COL + row] = mem_a.cons(depth=BM_MAX)

    c_groups = [
        [col * ROWS_PER_COL + row for row in range(ROWS_PER_COL)]
        for col in range(N_COLS)
    ]
    c_handles = []
    c_core_fifos = {}
    for col, group in zip(range(N_COLS), c_groups):
        g = len(group)
        host_fifo = ObjectFifo(c_l2_ty, name=f"outC_col{col}", to_stream=dims.C)
        subfifos = host_fifo.prod().join(
            [m * n * i for i in range(g)],
            depths=[BM_MAX] * g,
            obj_types=[c_ty] * g,
            names=[f"C_col{col}_row{row}" for row in range(g)],
            tile=Tile(col, 1),
        )
        c_handles.append(host_fifo.cons())
        for i, core in enumerate(group):
            c_core_fifos[core] = subfifos[i]

    b_fifos = {}
    b_core_fifos = {}
    for col in range(N_COLS):
        of = ObjectFifo(b_l2_ty, name=f"inB_col{col}")
        b_fifos[col] = of
        splits = of.cons().split(
            [k * n * row for row in range(ROWS_PER_COL)],
            obj_types=[b_ty] * ROWS_PER_COL,
            names=[f"B_col{col}_row{row}" for row in range(ROWS_PER_COL)],
            to_stream=[dims.B] * ROWS_PER_COL,
            tile=Tile(col, 1),
        )
        for row in range(ROWS_PER_COL):
            b_core_fifos[col * ROWS_PER_COL + row] = splits[row]

    barrier = WorkerRuntimeBarrier()
    ctrl_bufs = []
    workers = []
    for col in range(N_COLS):
        for row in range(ROWS_PER_COL):
            core = col * ROWS_PER_COL + row
            tile = Tile(col, 2 + row)
            ctrl = Buffer(
                type=ctrl_ty, name=f"rtp_mode_{core}", tile=tile, use_write_rtp=True
            )
            ctrl_bufs.append(ctrl)

            def core_fn(of_a, of_b, of_c, zero, matmul, ctrl_buf, barrier_arg):
                barrier_arg.wait_for_value(1)
                n_tiles = ctrl_buf[0]
                n_blocks = ctrl_buf[1]
                K_div_k = ctrl_buf[2]
                bm = ctrl_buf[3]
                barrier_arg.release_with_value(1)
                cond1 = arith.cmpi(arith.CmpIPredicate.eq, bm, constant(1, T.i32()))
                with if_(cond1):
                    for _ in range_(0, n_blocks):
                        for _ in range_(0, n_tiles):
                            elem_out = of_c.acquire(1)
                            zero(elem_out)
                            for _ in range_(0, K_div_k):
                                elem_in_a = of_a.acquire(1)
                                elem_in_b = of_b.acquire(1)
                                matmul(elem_in_a, elem_in_b, elem_out)
                                of_a.release(1)
                                of_b.release(1)
                            of_c.release(1)
                cond4 = arith.cmpi(arith.CmpIPredicate.eq, bm, constant(4, T.i32()))
                with if_(cond4):
                    for _ in range_(0, n_blocks):
                        for _ in range_(0, n_tiles):
                            outs = of_c.acquire(4)
                            for j in range(4):
                                zero(outs[j])
                            for _ in range_(0, K_div_k):
                                elem_in_b = of_b.acquire(1)
                                ins = of_a.acquire(4)
                                for j in range(4):
                                    matmul(ins[j], elem_in_b, outs[j])
                                of_a.release(4)
                                of_b.release(1)
                            of_c.release(4)

            workers.append(
                Worker(
                    core_fn,
                    [
                        a_mem[core],
                        b_core_fifos[core].cons(),
                        c_core_fifos[core].prod(),
                        zero_kernel,
                        matmul_kernel,
                        ctrl,
                        barrier,
                    ],
                    tile=tile,
                    stack_size=0xD00,
                )
            )

    # ---- Host sequence + taps: mode-dependent (this is what insts encode) ----
    g = GEOM[PRESET][MODE]
    M, K, N = g["M"], g["K"], g["N"]
    BM = g["BM"]
    n_blocks = g["n_blocks"]
    K_div_k = g["K_div_k"]
    active_cols = g["active_cols"]
    core_tile_counts = g["core_tile_counts"]
    counts_by_col = g["counts_by_col"]
    prefix_tiles = g["prefix_tiles"]
    A_tiles = TensorAccessPattern.full((M, K)).tile((m, k))

    # N-tile ownership is interleaved across the 4 core rows of each column:
    # (col, row, nt) -> prefix_tiles[col] + nt*ROWS_PER_COL + row.  That keeps
    # each row's four N tiles adjacent in the B token (rank-4 tap -> 1 BD) and
    # lets the joined C stream be drained with a compact rank-5 tap.

    def b_group_tap(col):
        count = counts_by_col[col]
        return TensorAccessPattern(
            (N, K),
            prefix_tiles[col] * n * K,
            [count, K_div_k, ROWS_PER_COL * n, k],
            [ROWS_PER_COL * n * K, k, K, 1],
        )

    def a_block_tap(nb):
        if BM == 1:
            return A_tiles[nb]
        return TensorAccessPattern(
            (M, K),
            nb * BM * m * K,
            [K_div_k, BM, m, k],
            [k, m * K, K, 1],
        )

    def c_block_tap(col, nb):
        count = counts_by_col[col]
        base = nb * BM * m * N + prefix_tiles[col] * n
        if BM == 1:
            return TensorAccessPattern(
                (M, N),
                base,
                [count, ROWS_PER_COL, m, n],
                [ROWS_PER_COL * n, n, N, 1],
            )
        return TensorAccessPattern(
            (M, N),
            base,
            [count, BM, ROWS_PER_COL, m, n],
            [ROWS_PER_COL * n, m * N, n, N, 1],
        )

    def sequence(A, B, C, a_hs, b_hs, c_hs):
        for core, b in enumerate(ctrl_bufs):
            b[0] = core_tile_counts[core]
            b[1] = n_blocks
            b[2] = K_div_k
            b[3] = BM
        barrier.set(1)
        for nb in range(n_blocks):
            # A TaskGroup per block: a single group across both M=512 blocks
            # exceeds the 16-BD limit on the shim tiles (C@outC_col0).
            tg = TaskGroup()
            for col in active_cols:
                a_hs[col].fill(
                    A,
                    tap=a_block_tap(nb).repeat(counts_by_col[col]),
                    group=tg,
                )
            for col in active_cols:
                b_hs[col].fill(B, tap=b_group_tap(col), group=tg)
            for col in active_cols:
                c_hs[col].drain(
                    C, tap=c_block_tap(col, nb), group=tg, wait=True
                )
            tg.finish()

    rt = Runtime(
        sequence,
        [
            A_ty,
            B_ty,
            C_ty,
            [a_fifos[col].prod() for col in range(N_COLS)],
            [b_fifos[col].prod() for col in range(N_COLS)],
            c_handles,
        ],
    )
    prog = Program(iron.get_current_device(), rt, workers=workers)
    return prog.resolve_program()


def _compile_kwargs(opts):
    return dict(PRESET=opts.preset, MODE=opts.MODE)


def _make_argparser():
    p = argparse.ArgumentParser(
        prog="Phoenix unified batched int8 GEMM (one PDI, 12 modes per preset)"
    )
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="e5-small",
        help="model preset whose 12 GEMM modes to compile",
    )
    p.add_argument("-MODE", type=int, required=True, help="mode index 0..11")
    add_compile_args(p)
    return p


def main():
    opts = _make_argparser().parse_args()
    from aie.utils.hostruntime.cli import run_design_cli

    run_design_cli(
        gemm_i8_unified,
        opts,
        compile_kwargs=_compile_kwargs,
        device=lambda args: device_from_args(args, n_cols=4),
    )


if __name__ == "__main__":
    main()
