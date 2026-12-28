#!/usr/bin/env python3
"""Batched int8 GEMM for Phoenix (XDNA1 / AIE2): 16 cores, N-striped.

Datapath: A [M, K] int8 row-major x W [N, K] int8 (each output channel
contiguous over K) -> C [M, N] int32.

This is the `npu-rag-mcp` encoder engine kernel (derived from the `npu`
repo's gemv_i8_nstripe.py, with the same 6-buffer XRT ABI: opcode, instr,
ninst, A, B, C).  Differences from the GEMV version:
  * N/n does not have to be >= 16: empty columns are simply not instantiated,
    so small-N projections (e.g. hidden=384, tile_n=32 -> 12 tiles) work;
  * M is a real batch of tokens (M = m for a single query, M > m for
    indexing / rerank batches), tiled by the kernel over M_div_m rows;
  * asserts that extra tiles are distributed by full columns so every active
    core in a column owns the same number of n-tiles.

Compile-only (xclbin + insts for the C++ XRT bridge):
  $env:NPU_RUNTIME='xrt'
  python gemm_i8_batched.py -M 64 -K 384 -N 1152 -m 64 -k 64 -n 32 \
    --dev npu --xclbin-path=... --insts-path=...

JIT run on the attached NPU with numpy verification:
  python gemm_i8_batched.py -M 64 -K 384 -N 1152 -m 64 -k 64 -n 32 --dev npu
"""

import argparse

import aie.iron as iron
import aie.iron.kernels as kernels
import numpy as np
from aie.helpers.taplib import TensorAccessPattern
from aie.iron import (
    CompileTime,
    In,
    ObjectFifo,
    Out,
    Program,
    Runtime,
    TaskGroup,
    Worker,
)
from aie.iron.controlflow import range_
from aie.iron.device import Tile
from aie.utils.benchmark import run_iters
from aie.utils.hostruntime.argparse import (
    add_benchmark_args,
    add_compile_args,
    add_trace_arg,
    device_from_args,
)
from aie.utils.hostruntime.cli import run_design_cli
from aie.utils.trace import TraceConfig
from aie.utils.verify import assert_close_with_benchmark


N_COLS = 4
ROWS_PER_COL = 4
N_CORES = N_COLS * ROWS_PER_COL  # Phoenix compute array: 4 columns x 4 rows


@iron.jit
def gemm_i8_batched(
    A: In,   # activations [M, K] int8, row-major
    B: In,   # weights [N, K] int8 (each out-channel contiguous over K)
    C: Out,  # output [M, N] int32
    *,
    M: CompileTime[int],
    K: CompileTime[int],
    N: CompileTime[int],
    m: CompileTime[int],
    k: CompileTime[int],
    n: CompileTime[int],
):
    dtype_in = np.int8
    dtype_out = np.int32

    assert M % m == 0
    assert K % k == 0
    assert N % n == 0
    N_div_n = N // n
    assert N_div_n >= 1, "at least one n-tile is required"
    # AIE2 vectorized int8 MMUL tile granularity (step_m*r, s, step_n*t):
    #   m % 16 == 0, k % 8 == 0, n % 16 == 0.
    assert m % 16 == 0, "tile m must be a multiple of 16 (AIE2 int8 vectorized)"
    assert k % 8 == 0, "tile k must be a multiple of 8"
    assert n % 16 == 0, "tile n must be a multiple of 16 (AIE2 int8 vectorized)"
    # Contiguous N-stripes per core: tile counts may differ between columns
    # but must be equal across the four rows of a column (the B/C group taps
    # assume one object = one tile from every row of the column).
    tiles_base = N_div_n // N_CORES
    tiles_extra = N_div_n % N_CORES
    assert tiles_extra % ROWS_PER_COL == 0, (
        f"N/n={N_div_n} must leave whole columns for the extra tiles "
        f"(N/n % 4 == {N_div_n % ROWS_PER_COL})"
    )

    matmul_kernel = kernels.mm(
        dim_m=m,
        dim_k=k,
        dim_n=n,
        input_dtype=dtype_in,
        output_dtype=dtype_out,
        b_col_maj=True,  # weights stored [N, K]
    )
    zero_kernel = kernels.zero(m * n, dtype_out)

    M_div_m = M // m
    K_div_k = K // k

    # Contiguous global stripes: first `extra` cores get one extra n-tile;
    # because extra is a multiple of 4, columns are either full-active or idle.
    tile_ranges = []
    tile_start = 0
    for core in range(N_CORES):
        count = tiles_base + (1 if core < tiles_extra else 0)
        tile_ranges.append((tile_start, tile_start + count))
        tile_start += count
    assert tile_start == N_div_n

    active_cores = [c for c in range(N_CORES) if tile_ranges[c][1] > tile_ranges[c][0]]
    active_cols = sorted({c // ROWS_PER_COL for c in active_cores})

    A_ty = np.ndarray[(M * K,), np.dtype[dtype_in]]
    B_ty = np.ndarray[(N * K,), np.dtype[dtype_in]]
    C_ty = np.ndarray[(M * N,), np.dtype[dtype_out]]
    a_ty = np.ndarray[(m, k), np.dtype[dtype_in]]
    b_ty = np.ndarray[(k, n), np.dtype[dtype_in]]  # weights are [N,K] row-major per tile
    b_l2_ty = np.ndarray[(ROWS_PER_COL * n * k,), np.dtype[dtype_in]]
    c_ty = np.ndarray[(m, n), np.dtype[dtype_out]]

    dims = matmul_kernel.stream_dims

    # One A FIFO per active column with to_stream=dims.A transformation.
    a_fifos = {}
    a_mem = {}
    for col in active_cols:
        of = ObjectFifo(a_ty, name=f"inA_col{col}")
        a_fifos[col] = of
        mem_a = of.cons().forward(
            name=f"memA_col{col}", to_stream=dims.A, tile=Tile(col, 1)
        )
        for row in range(ROWS_PER_COL):
            a_mem[col * ROWS_PER_COL + row] = mem_a.cons()

    # C outputs are joined 4:1 inside each active column; one host drain per column.
    c_groups = [
        [col * ROWS_PER_COL + row for row in range(ROWS_PER_COL)]
        for col in active_cols
    ]
    c_handles = []
    c_core_fifos = {}
    for col, group in zip(active_cols, c_groups):
        g = len(group)
        c_l2_ty = np.ndarray[(m * n * g,), np.dtype[dtype_out]]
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

    # One B FIFO per active column: each L2 object holds one (k,n) weight tile
    # for all four cores in the column.
    b_fifos = {}
    b_core_fifos = {}
    for col in active_cols:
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

    max_tiles_by_col = {}
    for col in active_cols:
        counts = [
            tile_ranges[col * ROWS_PER_COL + row][1]
            - tile_ranges[col * ROWS_PER_COL + row][0]
            for row in range(ROWS_PER_COL)
        ]
        assert len(set(counts)) == 1, "column rows must own equal tile counts"
        max_tiles_by_col[col] = counts[0]

    workers = []
    for col in active_cols:
        for row in range(ROWS_PER_COL):
            core = col * ROWS_PER_COL + row
            if core not in active_cores:
                continue
            n_tiles = tile_ranges[core][1] - tile_ranges[core][0]

            def core_fn(of_a, of_b, of_c, zero, matmul, n_tiles=n_tiles):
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

            workers.append(
                Worker(
                    core_fn,
                    [
                        a_mem[core],
                        b_core_fifos[core].cons(),
                        c_core_fifos[core].prod(),
                        zero_kernel,
                        matmul_kernel,
                    ],
                    tile=Tile(col, 2 + row),
                    stack_size=0xD00,
                )
            )

    A_tiles = TensorAccessPattern.full((M, K)).tile((m, k))

    def b_group_tap(col):
        """One object = four (n,k) tiles, one per core in this column."""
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
        """One drain object = one C tile from each core in the group."""
        starts = [tile_ranges[core][0] for core in group]
        count = tile_ranges[group[0]][1] - tile_ranges[group[0]][0]
        spacing = starts[1] - starts[0] if len(group) > 1 else 0
        return TensorAccessPattern(
            (M, N),
            tile_row * m * N + starts[0] * n,
            [count, len(group), m, n],
            [n, spacing * n, N, 1],
        )

    def sequence(A, B, C, a_hs, b_handles, c_hs):
        for tile_row in range(M_div_m):
            tg = TaskGroup()
            for col, a_h in zip(active_cols, a_hs):
                a_h.fill(
                    A,
                    tap=A_tiles[tile_row].repeat(max_tiles_by_col[col]),
                    group=tg,
                )
            for col, b_h in zip(active_cols, b_handles):
                b_h.fill(B, tap=b_group_tap(col), group=tg)
            for col, group, c_h in zip(active_cols, c_groups, c_hs):
                c_h.drain(
                    C, tap=c_group_tap(group, tile_row), group=tg, wait=True
                )
            tg.finish()

    rt = Runtime(
        sequence,
        [
            A_ty,
            B_ty,
            C_ty,
            [a_fifos[col].prod() for col in active_cols],
            [b_fifos[col].prod() for col in active_cols],
            c_handles,
        ],
    )
    prog = Program(iron.get_current_device(), rt, workers=workers)
    return prog.resolve_program()


def _compile_kwargs(opts):
    return dict(
        M=opts.M,
        K=opts.K,
        N=opts.N,
        m=opts.m,
        k=opts.k,
        n=opts.n,
    )


def _run_and_verify(opts):
    """JIT-run on hardware and verify against the numpy matmul reference."""
    rng = np.random.default_rng(1726250518)
    # int8 range // 4 keeps intermediate accumulation well inside int32
    A_np = rng.integers(-32, 32, size=(opts.M, opts.K), dtype=np.int8)
    B_np = rng.integers(-32, 32, size=(opts.N, opts.K), dtype=np.int8)

    A_t = iron.tensor(A_np.reshape(-1), dtype=np.int8, device="npu")
    B_t = iron.tensor(B_np.reshape(-1), dtype=np.int8, device="npu")
    C_t = iron.zeros(opts.M * opts.N, dtype=np.int32, device="npu")

    bench = run_iters(
        gemm_i8_batched.specialize(**_compile_kwargs(opts)),
        A_t,
        B_t,
        C_t,
        warmup=opts.warmup,
        iters=opts.iters,
    )

    # Reference: C[m,n] = sum_k A[m,k] * B[n,k]  (B stored [N,K])
    expected = kernels.mm_ref(A_np, B_np.T).astype(np.int32)
    actual = C_t.numpy().reshape(opts.M, opts.N)

    kernel = kernels.mm(
        dim_m=opts.m,
        dim_k=opts.k,
        dim_n=opts.n,
        input_dtype=np.int8,
        output_dtype=np.int32,
        b_col_maj=True,
    )
    tolerance = kernel.contract.tolerance
    if tolerance.kind == "bound":
        tolerance = None

    assert_close_with_benchmark(
        actual,
        expected,
        bench=bench,
        ops=2.0 * opts.M * opts.K * opts.N,
        tolerance=tolerance,
        fail_msg="output does not match A @ B^T (batched int8 GEMM)",
    )


def _make_argparser():
    p = argparse.ArgumentParser(prog="Phoenix batched int8 GEMM (npu-rag engine)")
    add_compile_args(p, short_dev=None)
    p.add_argument("-M", type=int, default=64, help="token rows in the batch")
    p.add_argument("-K", type=int, default=384, help="input features")
    p.add_argument("-N", type=int, default=1152, help="output features")
    p.add_argument("-m", type=int, default=64, help="tile M (mult of 16)")
    p.add_argument("-k", type=int, default=64, help="tile K (mult of 8)")
    p.add_argument("-n", type=int, default=32, help="tile N (mult of 16)")
    add_trace_arg(p, with_short=False)
    add_benchmark_args(p)
    return p


def main():
    opts = _make_argparser().parse_args()
    run_design_cli(
        gemm_i8_batched,
        opts,
        compile_kwargs=_compile_kwargs,
        run_and_verify=_run_and_verify,
        # All four Phoenix columns; each column owns four compute workers.
        device=lambda args: device_from_args(args, n_cols=4),
    )


if __name__ == "__main__":
    main()
