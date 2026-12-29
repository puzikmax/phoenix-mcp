#!/usr/bin/env python3
"""Compile the batched int8 GEMM kernels for npu-rag-mcp.

Runs under the Windows fastflow Python (`aie.iron`) with NPU_RUNTIME=xrt
(required: otherwise aiecc omits the 0x80000000 DDR fold on buffer args >= 5).

Usage (from phoenix-mcp):
  & "$HOME\\fastflow\\Scripts\\python.exe" engine\\kernels\\build_kernels.py \
      [--preset e5-small|qwen3-embedding-0.6b] [--kind unified|standalone] [--force]

Kinds:
  unified (default, used by npu-encoder):
      e5-small:  gemm_i8_e5u_64x64x32.xclbin + gemm_i8_e5u_m00..m11.bin
      qwen3:     gemm_i8_q3u_64x64x32.xclbin + gemm_i8_q3u_m00..m11.bin
      ONE PDI / hw_context for all 12 modes; MODE = variant*4 + shape,
      variants M=(64,256,512), shapes (QKV, O, GATEUP/UP, DOWN).
      All 12 MODE compiles must produce the same worker PDI; xclbins differ
      only in metadata (UniqueID/TimeStamp/UUID/section digests) - checked
      here by byte-diff count.
  standalone (shape benchmarks via gemm_bench):
      gemm_i8_<M>x<K>x<N>_64x64x<32|64>.{xclbin,bin} for each of the 12 shapes.

Preset shapes/tags and M_VARIANTS come from gemm_i8_unified.py (single source
of truth); the 12 unified modes are compiled in parallel (MAX_BUILD_WORKERS).
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "build" / "kernels"
KERNEL = HERE / "gemm_i8_batched.py"
UNIFIED_KERNEL = HERE / "gemm_i8_unified.py"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Single source of truth: shapes, tags and M variants live in the kernel file.
import gemm_i8_unified as unified_kernel  # noqa: E402

M_VARIANTS = unified_kernel.M_VARIANTS
TILE = (unified_kernel.m, unified_kernel.k, unified_kernel.n)
UNIFIED_PRESETS: dict[str, dict] = unified_kernel.PRESETS

MAX_BUILD_WORKERS = 6

# Standalone shapes (M, K, N, m, k, n) for gemm_bench.
PRESETS: dict[str, list[tuple[int, int, int, int, int, int]]] = {
    name: [(M, K, N, *TILE) for (M, K, N) in unified_kernel.mode_table(name)]
    for name in UNIFIED_PRESETS
}


def tag(M: int, K: int, N: int, m: int, k: int, n: int) -> str:
    return f"gemm_i8_{M}x{K}x{N}_{m}x{k}x{n}"


def compile_one(shape: tuple[int, int, int, int, int, int], out_dir: Path, force: bool) -> None:
    M, K, N, m, k, n = shape
    name = tag(M, K, N, m, k, n)
    xclbin = out_dir / f"{name}.xclbin"
    insts = out_dir / f"{name}.bin"
    if not force and xclbin.exists() and insts.exists():
        print(f"[skip] {name} (exists)")
        return
    env = os.environ.copy()
    env["NPU_RUNTIME"] = "xrt"
    cmd = [
        sys.executable,
        str(KERNEL),
        "-M", str(M), "-K", str(K), "-N", str(N),
        "-m", str(m), "-k", str(k), "-n", str(n),
        "--dev", "npu",
        f"--xclbin-path={xclbin}",
        f"--insts-path={insts}",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(HERE), env=env, capture_output=True, text=True)
    dt = time.time() - t0
    if proc.returncode != 0 or not xclbin.exists() or not insts.exists():
        sys.stderr.write(proc.stdout[-4000:] + "\n" + proc.stderr[-4000:] + "\n")
        raise SystemExit(f"[FAIL] {name} rc={proc.returncode} ({dt:.1f}s)")
    print(f"[ok] {name}  xclbin={xclbin.stat().st_size} B  insts={insts.stat().st_size} B  ({dt:.1f}s)")


def _compile_unified_mode(
    preset: str,
    mode: int,
    shape: tuple[int, int, int],
    tmp_root: Path,
    force: bool,
    env: dict[str, str],
) -> dict:
    """Compile one unified MODE into its tmp dir (thread-safe, own cwd)."""
    M, K, N = shape
    mdir = tmp_root / f"m{mode:02d}"
    mdir.mkdir(parents=True, exist_ok=True)
    mx = mdir / "kernel.xclbin"
    mi = mdir / "kernel.bin"
    out = {
        "mode": mode,
        "shape": (M, K, N),
        "xclbin": mx,
        "insts": mi,
        "cached": False,
        "dt": 0.0,
        "rc": None,
        "log": "",
    }
    if not force and mx.exists() and mi.exists():
        out["cached"] = True
        return out
    cmd = [
        sys.executable,
        str(UNIFIED_KERNEL),
        "--preset", preset,
        "-MODE", str(mode),
        "--dev", "npu",
        f"--xclbin-path={mx}",
        f"--insts-path={mi}",
    ]
    t0 = time.time()
    # cwd=mdir isolates any intermediate files aiecc writes to the working dir.
    proc = subprocess.run(cmd, cwd=str(mdir), env=env, capture_output=True, text=True)
    out["dt"] = time.time() - t0
    out["rc"] = proc.returncode
    if proc.returncode != 0 or not mx.exists() or not mi.exists():
        out["rc"] = proc.returncode or -2
        out["log"] = (proc.stdout[-4000:] + "\n" + proc.stderr[-4000:]).strip()
    return out


def compile_unified(preset: str, out_dir: Path, force: bool) -> None:
    cfg = UNIFIED_PRESETS[preset]
    m, k, n = TILE
    tag = cfg["tag"]
    modes = unified_kernel.mode_table(preset)
    xcl = out_dir / f"{tag}_{m}x{k}x{n}.xclbin"
    inst_files = [out_dir / f"{tag}_m{i:02d}.bin" for i in range(len(modes))]
    tmp_root = out_dir / cfg["tmp"]
    source_sha = hashlib.sha256(UNIFIED_KERNEL.read_bytes()).hexdigest()
    stamp = tmp_root / "source.sha256"
    try:
        cached_source = stamp.read_text(encoding="ascii").strip()
    except OSError:
        cached_source = ""
    source_cached = cached_source == source_sha
    if not force and not source_cached:
        shutil.rmtree(tmp_root, ignore_errors=True)
    if not force and source_cached and xcl.exists() and all(p.exists() for p in inst_files):
        print(f"[skip] unified {preset} ({xcl.name} + {len(inst_files)} insts exist)")
        return

    env = os.environ.copy()
    env["NPU_RUNTIME"] = "xrt"

    t0 = time.time()
    workers = min(MAX_BUILD_WORKERS, len(modes))
    results: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {
            ex.submit(_compile_unified_mode, preset, mode, shape, tmp_root, force, env): mode
            for mode, shape in enumerate(modes)
        }
        for fut in as_completed(futures):
            mode = futures[fut]
            try:
                results[mode] = fut.result()
            except Exception as exc:  # noqa: BLE001
                results[mode] = {
                    "mode": mode,
                    "shape": modes[mode],
                    "xclbin": tmp_root / f"m{mode:02d}" / "kernel.xclbin",
                    "insts": tmp_root / f"m{mode:02d}" / "kernel.bin",
                    "cached": False,
                    "dt": 0.0,
                    "rc": -1,
                    "log": f"worker exception: {exc!r}",
                }

    xclbins: list[Path] = []
    built_insts: list[Path] = []
    failures: list[dict] = []
    for mode, (M, K, N) in enumerate(modes):
        r = results[mode]
        if r["rc"] == 0:
            mx, mi = r["xclbin"], r["insts"]
            if r["cached"]:
                print(f"[mode {mode:2d}] M={M:3d} K={K:4d} N={N:4d}  (cached)")
            else:
                print(f"[mode {mode:2d}] M={M:3d} K={K:4d} N={N:4d}  "
                      f"xclbin={mx.stat().st_size} B insts={mi.stat().st_size} B ({r['dt']:.1f}s)")
            xclbins.append(mx)
            built_insts.append(mi)
        else:
            print(f"[mode {mode:2d}] M={M:3d} K={K:4d} N={N:4d}  FAIL rc={r['rc']}")
            failures.append(r)
    if failures:
        for r in failures:
            sys.stderr.write(f"--- mode {r['mode']} ({r['shape']}) ---\n{r['log']}\n")
        raise SystemExit(
            f"[FAIL] unified {preset}: {len(failures)} mode(s) failed: "
            + ", ".join(str(r["mode"]) for r in failures)
        )
    print(f"[ok] compiled {len(modes)} unified modes for {preset} in {time.time() - t0:.1f}s "
          f"(max {workers} workers)")

    # All MODE compiles must carry the same worker PDI: the xclbins may differ
    # only in metadata bytes (UUID/UniqueID/TimeStamp/section digests).
    ref = xclbins[0].read_bytes()
    max_diff_bytes = 0
    for mode in range(1, len(xclbins)):
        other = xclbins[mode].read_bytes()
        if len(other) != len(ref):
            raise SystemExit(f"[FAIL] xclbin size differs for mode {mode}: {len(other)} vs {len(ref)}")
        ndiff = sum(1 for a, b in zip(ref, other) if a != b)
        max_diff_bytes = max(max_diff_bytes, ndiff)
    if max_diff_bytes > 512:
        raise SystemExit(f"[FAIL] xclbins differ beyond metadata ({max_diff_bytes} bytes) - "
                         "worker PDI is not identical across MODE compiles")
    print(f"[ok] unified PDI identical across {len(xclbins)} modes "
          f"(max differing metadata bytes = {max_diff_bytes})")

    shutil.copyfile(xclbins[0], xcl)
    for i, src in enumerate(built_insts):
        shutil.copyfile(src, inst_files[i])
    tmp_root.mkdir(parents=True, exist_ok=True)
    stamp.write_text(source_sha + "\n", encoding="ascii")
    print(f"[ok] installed {xcl.name} ({xcl.stat().st_size} B) + "
          f"{len(inst_files)} inst streams into {out_dir}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="e5-small")
    ap.add_argument("--kind", choices=("unified", "standalone"), default="unified")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    opts = ap.parse_args()
    opts.out_dir.mkdir(parents=True, exist_ok=True)
    if opts.kind == "unified":
        compile_unified(opts.preset, opts.out_dir, opts.force)
    else:
        for shape in PRESETS[opts.preset]:
            compile_one(shape, opts.out_dir, opts.force)


if __name__ == "__main__":
    main()
