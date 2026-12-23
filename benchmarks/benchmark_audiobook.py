"""Measure MLX audiobook throughput and macOS memory without clearing caches."""

import argparse
import ctypes
import os
import threading
from _thread import interrupt_main
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import psutil
import torch

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


def footprint_gib():
    # Darwin proc_pid_rusage, RUSAGE_INFO_V0. The UUID occupies the first
    # two words, with ri_phys_footprint following ri_resident_size.
    usage = (ctypes.c_uint64 * 12)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(usage)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage failed")
    return usage[9] / 2**30


@contextmanager
def monitor_memory(stop_gib, reserve_gib):
    """Check during inference too, when the KV cache and activations are live."""
    done = threading.Event()
    peak = 0
    reason = None

    def sample():
        nonlocal peak, reason
        used = footprint_gib()
        available = psutil.virtual_memory().available / 2**30
        peak = max(peak, used)
        if used >= stop_gib or available < reserve_gib:
            reason = f"Stopping at {used:.2f} GiB footprint, {available:.2f} GiB available"
            return False
        return True

    def watch():
        while not done.wait(0.1):
            if not sample():
                interrupt_main()
                return

    if not sample():
        raise SystemExit(reason)
    worker = threading.Thread(target=watch, daemon=True)
    worker.start()
    try:
        yield lambda: peak
    except KeyboardInterrupt:
        if reason:
            raise SystemExit(reason) from None
        raise
    finally:
        done.set()
        worker.join()
    if reason or not sample():
        raise SystemExit(reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("passages", type=Path, help="UTF-8 text file with one passage per line")
    parser.add_argument("--prompt", help="Reference WAV, prepared once before timing")
    parser.add_argument("--language", default="tr")
    parser.add_argument("--batch-size", type=int, choices=range(1, 13), nargs="+", default=[4])
    parser.add_argument("--runs", type=int, default=1, help="Number of complete passes")
    parser.add_argument("--stop-gib", type=float, default=16, help="Maximum process footprint")
    parser.add_argument("--reserve-gib", type=float, default=3, help="Minimum available system memory")
    parser.add_argument("--serial-s3gen", action="store_true", help="Batch only T3 for comparison")
    args = parser.parse_args()
    texts = [s.strip() for s in args.passages.read_text(encoding="utf-8").splitlines() if s.strip()]
    if not texts or args.runs < 1 or min(args.stop_gib, args.reserve_gib) <= 0:
        parser.error("Provide nonempty text and positive run and memory limits")

    if max(args.batch_size) > len(texts):
        parser.error("Provide at least one full batch of passages for each requested size")

    torch.set_num_threads(4)
    with monitor_memory(args.stop_gib, args.reserve_gib):
        model = ChatterboxMultilingualTTS.from_local(args.checkpoint, device="mps", t3_model="v3")
        model.t3.enable_mlx()
        model.s3gen.enable_mlx()
        if args.prompt:
            model.prepare_conditionals(args.prompt)

    def measure(group, size):
        start = perf_counter()
        results = model.generate_batch(group, args.language, batch_size=size,
                                       parallel_s3gen=not args.serial_s3gen)
        torch.mps.synchronize()
        mx.synchronize()
        elapsed = perf_counter() - start
        count = sum(n for _, _, n in results)
        if len(results) != len(group) or any(
            not torch.isfinite(w).all() or w.abs().max() == 0 for w, _, _ in results
        ):
            raise RuntimeError("Missing, invalid or silent audio")
        footprint = footprint_gib()
        print(f"{len(group)} passages, {count} tokens in {elapsed:.2f}s, {count / elapsed:.1f} tok/s, "
              f"footprint {footprint:.2f} GiB, MLX cache {mx.get_cache_memory() / 2**30:.2f} GiB",
              flush=True)
        return count, elapsed

    for size in args.batch_size:
        with monitor_memory(args.stop_gib, args.reserve_gib) as peak:
            torch.manual_seed(42)
            print(f"Batch size {size}, warmup")
            measure(texts[:size], size)
            for run in range(args.runs):
                torch.manual_seed(42)
                total = seconds = 0
                for i in range(0, len(texts), size):
                    count, elapsed = measure(texts[i:i + size], size)
                    total += count
                    seconds += elapsed
                print(f"Batch {size}, pass {run + 1} averaged {total / seconds:.1f} tok/s, "
                      f"peak sampled footprint {peak():.2f} GiB", flush=True)


if __name__ == "__main__":
    main()
