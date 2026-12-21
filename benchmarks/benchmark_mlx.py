"""Compare warmed single-request V3 throughput on MPS with and without MLX."""

import argparse
import os
from statistics import median
from time import perf_counter
from unittest.mock import patch

os.environ.setdefault("TQDM_DISABLE", "1")

import torch

from chatterbox.mtl_tts import ChatterboxMultilingualTTS


def measure(model, args):
    t3_seconds = 0.0
    inference = model.t3.inference

    def timed_inference(**kwargs):
        nonlocal t3_seconds
        torch.mps.synchronize()
        start = perf_counter()
        tokens = inference(**kwargs)
        torch.mps.synchronize()
        t3_seconds += perf_counter() - start
        return tokens

    torch.manual_seed(args.seed)
    with patch.object(model.t3, "inference", timed_inference):
        torch.mps.synchronize()
        start = perf_counter()
        wav, _, count = model.generate(args.text, language_id=args.language)
        torch.mps.synchronize()
        elapsed = perf_counter() - start
    if not torch.isfinite(wav).all() or wav.abs().max() == 0:
        raise RuntimeError("Synthesis returned invalid or silent audio")
    print(f"  {count} tokens, {wav.shape[-1] / model.sr:.2f}s audio in {elapsed:.2f}s, "
          f"T3 {count / t3_seconds:.1f} tok/s, full {count / elapsed:.1f} tok/s")
    return count / elapsed, wav


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", help="Local multilingual V3 checkpoint directory")
    parser.add_argument("--text", default="Merhaba dünya! Bugün hava çok güzel, birlikte yürüyüşe çıkalım.")
    parser.add_argument("--language", default="tr")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--prompt", help="Optional audio prompt to prepare once before timing")
    args = parser.parse_args()
    if args.runs < 1 or not torch.backends.mps.is_available():
        parser.error("Requires MPS and at least one timed run")

    torch.set_num_threads(4)
    model = ChatterboxMultilingualTTS.from_local(args.checkpoint, device="mps", t3_model="v3")
    if args.prompt:
        model.prepare_conditionals(args.prompt)

    rates = []
    for label, enable in (("PyTorch MPS", None), ("MLX T3", model.t3.enable_mlx),
                          ("MLX T3 + S3Gen", model.s3gen.enable_mlx)):
        if enable:
            start = perf_counter()
            enable()
            print(f"{label} conversion {perf_counter() - start:.2f}s")
        print(f"{label} warmup")
        measure(model, args)
        print(f"{label} timed runs")
        runs = [measure(model, args) for _ in range(args.runs)]
        rates.append(median(rate for rate, _ in runs))
        if label == "MLX T3":
            reference = runs[-1][1].double()
    output = runs[-1][1].double()
    if reference.shape == output.shape:
        snr = 20 * torch.log10(reference.norm() / (reference - output).norm())
        print(f"Seeded waveform SNR with MLX T3 held fixed: {snr:.1f} dB")
    print("Median end-to-end " + " -> ".join(f"{rate:.1f}" for rate in rates) + " tok/s")


if __name__ == "__main__":
    main()
