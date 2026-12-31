"""End-to-end offline verification script.

Generates or reads a test video + reference image + bbox, runs VisualTargetEngine
(YOLOE Visual-Prompt + DINOv2 + Drone GMC Tracker), and writes an annotated MP4 output.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import config
from core.engine import VisualTargetEngine
from core.types import BBox, PipelineStats
from stream.visualizer import draw_overlay


def run_offline_test(
    video_path: str,
    ref_image_path: str,
    bbox_xyxy: tuple[float, float, float, float],
    output_path: str,
    max_frames: int = 120,
) -> None:
    engine = VisualTargetEngine(config)

    ref_img = cv2.imread(ref_image_path)
    if ref_img is None:
        raise FileNotFoundError(f"Cannot read reference image: {ref_image_path}")

    tpl = engine.set_reference(ref_img, BBox(*bbox_xyxy), label="RefTarget")
    print(f"[OK] Reference encoded: template_id={tpl.template_id}, prototypes={tpl.dino_prototypes.shape}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_count = 0
    infer_times: list[float] = []
    gmc_times: list[float] = []
    t_start = time.perf_counter()

    while frame_count < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        tracks, infer_ms, gmc_ms = engine.process_frame(frame)
        if infer_ms > 0:
            infer_times.append(infer_ms)
        if gmc_ms > 0:
            gmc_times.append(gmc_ms)

        elapsed = max(time.perf_counter() - t_start, 1e-3)
        stats = PipelineStats(
            running=True,
            has_template=True,
            template_id=tpl.template_id,
            input_fps=fps,
            output_fps=(frame_count + 1) / elapsed,
            infer_ms=float(np.mean(infer_times[-10:])) if infer_times else 0.0,
            gmc_ms=float(np.mean(gmc_times[-10:])) if gmc_times else 0.0,
            active_tracks=len(tracks),
            total_frames=frame_count + 1,
        )
        vis = draw_overlay(frame, tracks, stats, template=tpl)
        writer.write(vis)
        frame_count += 1

    cap.release()
    writer.release()

    total_time = time.perf_counter() - t_start
    print(
        f"[DONE] Processed {frame_count} frames in {total_time:.2f}s "
        f"({frame_count / max(total_time, 1e-3):.1f} FPS) | "
        f"avg infer={np.mean(infer_times) if infer_times else 0:.1f}ms, "
        f"avg gmc={np.mean(gmc_times) if gmc_times else 0:.1f}ms -> {output_path}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline verification for Target Find engine")
    parser.add_argument("--video", required=True, help="Input video file path")
    parser.add_argument("--ref", required=True, help="Reference image path")
    parser.add_argument("--bbox", nargs=4, type=float, required=True, metavar=("X1", "Y1", "X2", "Y2"))
    parser.add_argument("--out", default="output_verified.mp4", help="Output annotated MP4 path")
    parser.add_argument("--max-frames", type=int, default=120)
    args = parser.parse_args()

    run_offline_test(args.video, args.ref, tuple(args.bbox), args.out, args.max_frames)


if __name__ == "__main__":
    main()
