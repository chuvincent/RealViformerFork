#!/usr/bin/env python3
"""Benchmark RealViformer on CUDA, MPS, or CPU without output-file I/O."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from archs.realviformer_arch import RealViformer
from data_util import read_img_seq


IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--input-frames", required=True, type=Path)
    parser.add_argument("--reference-frames", type=Path, default=None)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--chunk-size", type=int, default=5)
    parser.add_argument("--max-chunks", type=int, default=None)
    parser.add_argument("--pad-tail", action="store_true")
    parser.add_argument("--device", choices=("auto", "mps", "cuda", "cpu"), default="auto")
    parser.add_argument("--precision", choices=("float32", "float16"), default="float32")
    parser.add_argument("--warmup-iters", type=int, default=1)
    return parser.parse_args()


def select_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    return torch.device(name)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def frame_paths(folder: Path) -> list[Path]:
    paths = sorted(path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise FileNotFoundError(f"No image frames found in {folder}")
    return paths


def plan_chunks(
    paths: list[Path],
    chunk_size: int,
    pad_tail: bool,
    max_chunks: int | None,
) -> list[tuple[list[Path], int]]:
    chunks = []
    for index, start in enumerate(range(0, len(paths), chunk_size)):
        if max_chunks is not None and index >= max_chunks:
            break
        chunk = paths[start : start + chunk_size]
        original_count = len(chunk)
        if original_count < chunk_size:
            if not pad_tail:
                break
            chunk = chunk + [chunk[-1]] * (chunk_size - original_count)
        chunks.append((chunk, original_count))
    return chunks


def make_batch(paths: list[Path], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    frames = read_img_seq([str(path) for path in paths])
    return frames.unsqueeze(0).to(device=device, dtype=dtype)


def make_model(weights: Path, device: torch.device, dtype: torch.dtype) -> tuple[RealViformer, dict[str, Any]]:
    model = RealViformer(
        num_feat=48,
        num_blocks=[2, 3, 4, 1],
        spynet_path=None,
        heads=[1, 2, 4],
        ffn_expansion_factor=2.66,
        merge_head=2,
        bias=False,
        LayerNorm_type="BiasFree",
        ch_compress=True,
        squeeze_factor=[4, 4, 4],
        masked=True,
    )
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    params = checkpoint["params"] if isinstance(checkpoint, dict) and "params" in checkpoint else checkpoint
    load_result = model.load_state_dict(params, strict=False)
    model.eval().to(device=device, dtype=dtype)
    synchronize(device)
    return model, {
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
    }


def compare_output(
    output: torch.Tensor,
    reference_paths: list[Path],
    start: int,
    count: int,
) -> dict[str, Any]:
    output_np = output.detach().float().cpu().numpy()
    total_abs = 0.0
    total_sq = 0.0
    total_count = 0
    max_abs = 0
    for local_index in range(count):
        prediction = np.clip(output_np[0, local_index], 0.0, 1.0)
        prediction = np.rint(np.transpose(prediction, (1, 2, 0)) * 255.0).astype(np.uint8)
        reference = cv2.imread(str(reference_paths[start + local_index]), cv2.IMREAD_COLOR)
        if reference is None:
            raise ValueError(f"Failed to read reference frame {reference_paths[start + local_index]}")
        reference = cv2.cvtColor(reference, cv2.COLOR_BGR2RGB)
        difference = prediction.astype(np.int16) - reference.astype(np.int16)
        total_abs += float(np.abs(difference).sum())
        total_sq += float((difference.astype(np.float64) ** 2).sum())
        total_count += difference.size
        max_abs = max(max_abs, int(np.abs(difference).max()))
    return {
        "absolute_sum": total_abs,
        "squared_sum": total_sq,
        "pixel_count": total_count,
        "max_abs_error": max_abs,
    }


def memory_snapshot(device: torch.device) -> dict[str, int]:
    if device.type == "mps":
        return {
            "current_allocated_bytes": int(torch.mps.current_allocated_memory()),
            "driver_allocated_bytes": int(torch.mps.driver_allocated_memory()),
            "recommended_max_bytes": int(torch.mps.recommended_max_memory()),
        }
    if device.type == "cuda":
        return {
            "current_allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        }
    return {}


def main() -> int:
    args = parse_args()
    if args.chunk_size < 2:
        raise ValueError("--chunk-size must be at least 2")
    if args.warmup_iters < 0:
        raise ValueError("--warmup-iters must be non-negative")

    device = select_device(args.device)
    dtype = torch.float16 if args.precision == "float16" else torch.float32
    paths = frame_paths(args.input_frames)
    chunks = plan_chunks(paths, args.chunk_size, args.pad_tail, args.max_chunks)
    references = frame_paths(args.reference_frames) if args.reference_frames else None

    process_start = time.perf_counter()
    load_start = time.perf_counter()
    model, weights_report = make_model(args.weights, device, dtype)
    load_seconds = time.perf_counter() - load_start

    warmups = []
    if args.warmup_iters and chunks:
        warmup_batch = make_batch(chunks[0][0], device, dtype)
        for iteration in range(args.warmup_iters):
            start = time.perf_counter()
            with torch.inference_mode():
                warmup_output = model(warmup_batch)
            synchronize(device)
            warmups.append({"iteration": iteration, "seconds": round(time.perf_counter() - start, 6)})
            del warmup_output
        del warmup_batch

    chunk_reports = []
    comparisons = []
    prediction_total = 0.0
    batch_total = 0.0
    processed = 0
    for chunk, original_count in chunks:
        batch_start = time.perf_counter()
        batch = make_batch(chunk, device, dtype)
        synchronize(device)
        batch_seconds = time.perf_counter() - batch_start

        prediction_start = time.perf_counter()
        with torch.inference_mode():
            output = model(batch)
        synchronize(device)
        prediction_seconds = time.perf_counter() - prediction_start

        if references is not None:
            comparisons.append(compare_output(output, references, processed, original_count))
        chunk_reports.append(
            {
                "chunk_start": processed,
                "frames_in": original_count,
                "batch_seconds": round(batch_seconds, 6),
                "prediction_seconds": round(prediction_seconds, 6),
                "input_shape": list(batch.shape),
                "output_shape": list(output.shape),
                "memory": memory_snapshot(device),
            }
        )
        processed += original_count
        batch_total += batch_seconds
        prediction_total += prediction_seconds
        del output, batch

    comparison_report: dict[str, Any] | None = None
    if comparisons:
        absolute_sum = sum(item["absolute_sum"] for item in comparisons)
        squared_sum = sum(item["squared_sum"] for item in comparisons)
        pixel_count = sum(item["pixel_count"] for item in comparisons)
        mse = squared_sum / pixel_count
        comparison_report = {
            "frames": processed,
            "mean_abs_error": round(absolute_sum / pixel_count, 6),
            "mean_rmse": round(math.sqrt(mse), 6),
            "psnr_db": round(20.0 * math.log10(255.0 / math.sqrt(mse)), 6) if mse else 100.0,
            "max_abs_error": max(item["max_abs_error"] for item in comparisons),
        }

    report = {
        "runner": "pytorch-realviformer-benchmark",
        "torch_version": torch.__version__,
        "device": str(device),
        "precision": args.precision,
        "weights": str(args.weights),
        "weights_report": weights_report,
        "input_frames": str(args.input_frames),
        "input_count": len(paths),
        "processed_count": processed,
        "chunk_size": args.chunk_size,
        "load_seconds": round(load_seconds, 6),
        "warmups": warmups,
        "batch_seconds": round(batch_total, 6),
        "prediction_seconds": round(prediction_total, 6),
        "elapsed_seconds": round(time.perf_counter() - process_start, 6),
        "final_memory": memory_snapshot(device),
        "chunks": chunk_reports,
        "comparison": comparison_report,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Processed {processed} frames with PyTorch on {device}")
    print(f"Report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
