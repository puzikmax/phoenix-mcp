#!/usr/bin/env python3
"""Single-PDI unified batched int8 GEMM for Qwen3-Embedding-0.6B.

One xclbin (one worker PDI, one hw_context) serves all 12 Qwen3-0.6B GEMM
modes: 4 projections (fused QKV, O, fused gate+up, down) x 3 M variants
(64, 256, 512). Per-mode runtime instruction streams (`.bin`) differ only in
the host runtime sequence (RTP mode write + FIFO taps); the worker program is
identical for every MODE compile.

Mode table (MODE = vi*4 + shape):
  0..3   M=64   QKV(1024,4096) O(2048,1024) GATEUP(1024,6144) DOWN(3072,1024)
  4..7   M=256  ...
  8..11  M=512  ...

QKV rows: [Q(2048); K(1024); V(1024)] (16 q heads, 8 kv heads, head_dim=128).
GATEUP rows: [gate(3072); up(3072)].

Tile geometry fixed: m=64, k=64, n=32, 16 cores (4 cols x 4 rows), N-striped.
(n=64 overflowed AIE core program memory by 432 B; n=32 matches the e5 tile
and keeps every N/n divisible by N_CORES for all four projections.)
Same 6-buffer XRT ABI as gemm_i8_batched.py:
  0 opcode, 1 instr, 2 ninst, 3 A, 4 B, 5 C.

Compile-only (one MODE per invocation; all MODEs must yield the same xclbin):
  $env:NPU_RUNTIME='xrt'
  python gemm_i8_qwen3.py -MODE 0 --dev npu --xclbin-path=... --insts-path=...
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

M_VARIANTS = (64, 256, 512)
SHAPES = (
    (1024, 4096),  # fused QKV: 16*128 Q + 8*128 K + 8*128 V
    (2048, 1024),  # attention output projection
    (1024, 6144),  # fused gate + up (2 x 3072)
    (3072, 1024),  # FFN down
)
N_SHAPES = len(SHAPES)
N_MODES = len(M_VARIANTS) * N_SHAPES
MODE_TABLE = [
    (M, K, N) for M in M_VARIANTS for (K, N) in SHAPES
]


def mode_geometry(mode: int) -> dict:
    """Static per-mode tiling metadata (same rules as gemm_i8_batched.py)."""
    M, K, N = MODE_TABLE[mode]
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
    active_cores = [c for c in range(N_CORES) if tile_ranges[c][1] > tile_ranges[c][0]]
    active_cols = sorted({c // ROWS_PER_COL for c in active_cores})
    max_tiles_by_col = {}
    for col in active_cols:
        counts = [
            tile_ranges[col * ROWS_PER_COL + row][1]
            - tile_ranges[col * ROWS_PER_COL + row][0]
            for row in range(ROWS_PER_COL)
        ]
        assert len(set(counts)) == 1, "column rows must own equal tile counts"
        max_tiles_by_col[col] = counts[0]
    return {
        "M": M,
        "K": K,
        "N": N,
        "M_div_m": M // m,
        "K_div_k": K // k,
        "tile_ranges": tile_ranges,
        "active_cols": active_cols,
        "max_tiles_by_col": max_tiles_by_col,
    }


GEOM = [mode_geometry(mode) for mode in range(N_MODES)]


def _acquire_loop_emit(of_a, of_b, of_c, zero, matmul, M_div_m, K_div_k, n_tiles):
    """Emit the FIFO acquire/compute/release loops with static bounds."""
    for _ in range_(M_div_m) if M_div_m > 1 else range(1):
        for _ in range_(n_tiles) if n_tiles > 1 else range(1):
            elem_out = of_c.acquire(1)
            zero(elem_out)
            for _ in range_(K_div_k) if K_div_k > 1 else range(1):
                elem_in_a = of_a.acquire(1)
                elem_in_b = of_b.acquire(1)
                matmul(elem_in_a, elem_in_b, elem_out)
                of_a.release(1)
                of_b.release(1)
            of_c.release(1)


@iron.jit
def gemm_i8_qwen3(
    A: In,
    B: In,
    C: Out,
    *,
    MODE: CompileTime[int],
):
    dtype_in = np.int8
    dtype_out = np.int32
    assert 0 <= MODE < N_MODES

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

    A_ty = np.ndarray[(MODE_TABLE[MODE][0] * MODE_TABLE[MODE][1],), np.dtype[dtype_in]]
    B_ty = np.ndarray[(MODE_TABLE[MODE][1] * MODE_TABLE[MODE][2],), np.dtype[dtype_in]]
    C_ty = np.ndarray[(MODE_TABLE[MODE][0] * MODE_TABLE[MODE][2],), np.dtype[dtype_out]]

    a_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    b_ty = np.ndarray[(k, n), np.dtype[dtype_in]]
    b_l2_ty = np.ndarray[(ROWS_PER_COL * n * k,), np.dtype[dtype_in]]
    c_ty = np.ndarray[(m, n), np.dtype[dtype_out]]
    c_l2_ty = np.ndarray[(m * n * ROWS_PER_COL,), np.dtype[dtype_out]]
    ctrl_ty = np.ndarray[(32,), np.dtype[np.int32]]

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
            a_mem[col * ROWS_PER_COL + row] = mem_a.cons()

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

            # Static per-core plan: (mode, n_tiles, M_div_m, K_div_k) only for
            # modes where this core is active (inactive columns skip the body).
            plan = []
            for mi in range(N_MODES):
                g = GEOM[mi]
                lo, hi = g["tile_ranges"][core]
                n_tiles = hi - lo
                if n_tiles > 0:
                    plan.append((mi, n_tiles, g["M_div_m"], g["K_div_k"]))

            def core_fn(
                of_a, of_b, of_c, zero, matmul, ctrl_buf, barrier_arg, plan=plan
            ):
                barrier_arg.wait_for_value(1)
                mode = ctrl_buf[0]
                barrier_arg.release_with_value(1)
                for mi, n_tiles, M_div_m, K_div_k in plan:
                    cond = arith.cmpi(
                        arith.CmpIPredicate.eq, mode, constant(mi, T.i32())
                    )
                    with if_(cond):
                        _acquire_loop_emit(
                            of_a, of_b, of_c, zero, matmul,
                            M_div_m, K_div_k, n_tiles,
                        )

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
    g = GEOM[MODE]
    M, K, N = g["M"], g["K"], g["N"]
    M_div_m = g["M_div_m"]
    K_div_k = g["K_div_k"]
    active_cols = g["active_cols"]
    max_tiles_by_col = g["max_tiles_by_col"]
    tile_ranges = g["tile_ranges"]
    A_tiles = TensorAccessPattern.full((M, K)).tile((m, k))

    def b_group_tap(col):
        first = col * ROWS_PER_COL
        starts = [tile_ranges[first + row][0] for row in range(ROWS_PER_COL)]
        count = tile_ranges[first][1] - tile_ranges[first][0]
        return TensorAccessPattern(
            (N, K),
            starts[0] * n * K,
            [count, K_div_k, ROWS_PER_COL, n, k],
            [n * K, k, count * n * K, K, 1],
        )

    def c_group_tap(group, tile_row):
        starts = [tile_ranges[cor][0] for cor in group]
        count = tile_ranges[group[0]][1] - tile_ranges[group[0]][0]
        spacing = starts[1] - starts[0] if len(group) > 1 else 0
        return TensorAccessPattern(
            (M, N),
            tile_row * m * N + starts[0] * n,
            [count, len(group), m, n],
            [n, spacing * n, N, 1],
        )

    def sequence(A, B, C, a_hs, b_hs, c_hs):
        for b in ctrl_bufs:
            b[0] = MODE
        barrier.set(1)
        for tile_row in range(M_div_m):
            tg = TaskGroup()
            for col in active_cols:
                a_hs[col].fill(
                    A,
                    tap=A_tiles[tile_row].repeat(max_tiles_by_col[col]),
                    group=tg,
                )
            for col in active_cols:
                b_hs[col].fill(B, tap=b_group_tap(col), group=tg)
            for col in active_cols:
                c_hs[col].drain(
                    C, tap=c_group_tap(c_groups[col], tile_row), group=tg, wait=True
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
    return dict(MODE=opts.MODE)


def _make_argparser():
    p = argparse.ArgumentParser(
        prog="Phoenix unified batched int8 GEMM (Qwen3-Embedding-0.6B, one PDI, 12 modes)"
    )
    p.add_argument("-MODE", type=int, required=True, help="mode index 0..11")
    add_compile_args(p)
    return p


def main():
    opts = _make_argparser().parse_args()
    from aie.utils.hostruntime.cli import run_design_cli

    run_design_cli(
        gemm_i8_qwen3,
        opts,
        compile_kwargs=_compile_kwargs,
        device=lambda args: device_from_args(args, n_cols=4),
    )


if __name__ == "__main__":
    main()
