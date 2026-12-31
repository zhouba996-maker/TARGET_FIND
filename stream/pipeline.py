from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

from config import AppConfig
from core.alerts import AlertManager
from core.engine import VisualTargetEngine
from core.types import PipelineStats
from .reader import LatestFrameReader
from .visualizer import draw_overlay
from .writer import FFmpegStreamWriter

logger = logging.getLogger(__name__)


class LiveStreamPipeline:
    """End-to-end live RTMP/video analysis pipeline with dual-view preview & webhook alerts.

    - Decouples ingestion (LatestFrameReader) from GPU inference & RTMP publishing
    - Publishes both Raw MJPEG and AI Annotated MJPEG for side-by-side comparison
    - Supports independent hot-toggle of RTMP push without restarting analysis
    """

    def __init__(
        self,
        task_id: str,
        task_name: str,
        engine: VisualTargetEngine,
        alerts: AlertManager,
        cfg: AppConfig,
    ):
        self.task_id = task_id
        self.task_name = task_name
        self.engine = engine
        self.alerts = alerts
        self.cfg = cfg

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._reader: Optional[LatestFrameReader] = None
        self._writer: Optional[FFmpegStreamWriter] = None

        # Dual preview streams: AI annotated + clean Raw (encoded on-demand only when viewers are active)
        self._ai_jpeg: Optional[bytes] = None
        self._ai_seq: int = 0
        self._ai_cond = threading.Condition()
        self._ai_last_viewer_ts: float = 0.0

        self._raw_jpeg: Optional[bytes] = None
        self._raw_seq: int = 0
        self._raw_cond = threading.Condition()
        self._raw_last_viewer_ts: float = 0.0
        self._latest_raw_frame: Optional[np.ndarray] = None

        # Independent RTMP push toggle
        self._push_enabled: bool = False
        self._push_url: str = cfg.default_output_url
        self._push_fps: int = cfg.output_fps
        self._push_dirty: bool = False

        self._stats = PipelineStats(
            task_id=task_id,
            task_name=task_name,
            input_url=cfg.default_input_url,
            output_url=cfg.default_output_url,
        )

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def get_stats(self) -> PipelineStats:
        with self._lock:
            active = self.engine.active_targets
            self._stats.task_id = self.task_id
            self._stats.task_name = self.task_name
            self._stats.has_template = len(active) > 0
            self._stats.target_count = len(active)
            self._stats.view_count = sum(t.view_count for t in active)
            self._stats.debug_overlay = self.engine.debug_overlay
            self._stats.running = self.is_running
            self._stats.pushing = self.is_running and self._push_enabled
            self._stats.output_url = self._push_url
            self._stats.alert_count = self.alerts.total_alerts
            self._stats.updated_at = time.time()
            return PipelineStats(**self._stats.__dict__)

    def start(
        self,
        input_url: str,
        output_url: str = "",
        output_fps: Optional[int] = None,
        enable_push: bool = False,
    ) -> None:
        self.stop()
        self._stop_event.clear()

        fps = output_fps or self.cfg.output_fps
        with self._lock:
            self._push_url = output_url
            self._push_fps = fps
            self._push_enabled = bool(enable_push and output_url)
            self._push_dirty = self._push_enabled
            active = self.engine.active_targets
            self._stats = PipelineStats(
                task_id=self.task_id,
                task_name=self.task_name,
                running=True,
                pushing=self._push_enabled,
                debug_overlay=self.engine.debug_overlay,
                input_url=input_url,
                output_url=output_url,
                has_template=len(active) > 0,
                target_count=len(active),
                view_count=sum(t.view_count for t in active),
                alert_count=self.alerts.total_alerts,
            )

        self.alerts.reset_tracking_state()
        self._reader = LatestFrameReader(input_url)
        self._reader.start()

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"Pipeline-{self.task_id}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "[%s] Pipeline started: input=%s, push=%s (%s)",
            self.task_id,
            input_url,
            self._push_enabled,
            output_url or "-",
        )

    def start_push(self, output_url: str, output_fps: Optional[int] = None) -> None:
        with self._lock:
            self._push_url = output_url
            if output_fps is not None:
                self._push_fps = int(output_fps)
            self._push_enabled = True
            self._push_dirty = True
            self._stats.pushing = self.is_running
            self._stats.output_url = output_url
            self._stats.last_error = ""
        logger.info("[%s] RTMP push enabled -> %s (%dfps)", self.task_id, output_url, self._push_fps)

    def stop_push(self) -> None:
        with self._lock:
            self._push_enabled = False
            self._push_dirty = True
            self._stats.pushing = False
            self._stats.encoder_name = "preview-only"
        logger.info("[%s] RTMP push disabled.", self.task_id)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=4.0)
            self._thread = None
        if self._reader is not None:
            self._reader.stop()
            self._reader = None
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        with self._lock:
            self._push_enabled = False
            self._push_dirty = False
            self._stats.running = False
            self._stats.pushing = False
        logger.info("[%s] Pipeline stopped.", self.task_id)

    def wait_next_ai_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[Optional[bytes], int]:
        self._ai_last_viewer_ts = time.monotonic()
        with self._ai_cond:
            if self._ai_seq == last_seq:
                self._ai_cond.wait(timeout=timeout)
            return self._ai_jpeg, self._ai_seq

    def wait_next_raw_jpeg(self, last_seq: int, timeout: float = 1.0) -> tuple[Optional[bytes], int]:
        self._raw_last_viewer_ts = time.monotonic()
        with self._raw_cond:
            if self._raw_seq == last_seq:
                self._raw_cond.wait(timeout=timeout)
            return self._raw_jpeg, self._raw_seq

    def get_latest_raw_jpeg(self) -> Optional[bytes]:
        with self._lock:
            if self._latest_raw_frame is None:
                return None
            frame = self._latest_raw_frame.copy()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return buf.tobytes() if ok else None

    @staticmethod
    def _encode_preview(frame_bgr: np.ndarray, max_w: int = 960, quality: int = 78) -> Optional[bytes]:
        h, w = frame_bgr.shape[:2]
        if w > max_w:
            scale = max_w / float(w)
            frame_bgr = cv2.resize(frame_bgr, (max_w, max(2, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        return buf.tobytes() if ok else None

    def _publish_jpegs(self, raw_bgr: np.ndarray, ai_bgr: np.ndarray) -> None:
        now = time.monotonic()
        # On-demand encoding: only spend CPU on streams with active browser viewers in the last 3s
        if (now - self._ai_last_viewer_ts) <= 3.0:
            buf_ai = self._encode_preview(ai_bgr, max_w=960, quality=78)
            if buf_ai is not None:
                with self._ai_cond:
                    self._ai_jpeg = buf_ai
                    self._ai_seq += 1
                    self._ai_cond.notify_all()

        if (now - self._raw_last_viewer_ts) <= 3.0:
            buf_raw = self._encode_preview(raw_bgr, max_w=960, quality=75)
            if buf_raw is not None:
                with self._raw_cond:
                    self._raw_jpeg = buf_raw
                    self._raw_seq += 1
                    self._raw_cond.notify_all()

    def _run_loop(self) -> None:
        last_seq = -1
        fps_start = time.monotonic()
        fps_count = 0
        out_fps = 0.0
        writer_retry_at = 0.0
        ema_infer = 0.0
        ema_gmc = 0.0

        try:
            while not self._stop_event.is_set():
                if self._reader is None:
                    break

                frame, seq, _ = self._reader.read_latest(last_seq)
                if frame is None:
                    with self._lock:
                        self._stats.input_fps = self._reader.measured_fps
                        self._stats.last_error = self._reader.last_error
                    time.sleep(0.005)
                    continue
                last_seq = seq
                h, w = frame.shape[:2]
                with self._lock:
                    self._latest_raw_frame = frame

                with self._lock:
                    push_enabled = self._push_enabled
                    push_url = self._push_url
                    push_fps = self._push_fps
                    push_dirty = self._push_dirty
                    self._push_dirty = False

                if push_dirty:
                    if self._writer is not None:
                        self._writer.close()
                        self._writer = None
                    writer_retry_at = 0.0

                if push_enabled and push_url and self._writer is None and time.monotonic() >= writer_retry_at:
                    writer = FFmpegStreamWriter(
                        output_url=push_url,
                        width=w,
                        height=h,
                        fps=push_fps,
                        bitrate=self.cfg.output_bitrate,
                        prefer_nvenc=self.cfg.prefer_nvenc,
                    )
                    if writer.open():
                        self._writer = writer
                    else:
                        writer_retry_at = time.monotonic() + 3.0
                        with self._lock:
                            self._stats.last_error = writer.last_error

                tracks, debug_cands, infer_ms, gmc_ms = self.engine.process_frame(frame)
                if infer_ms > 0:
                    ema_infer = infer_ms if ema_infer == 0 else (0.7 * ema_infer + 0.3 * infer_ms)
                if gmc_ms > 0:
                    ema_gmc = gmc_ms if ema_gmc == 0 else (0.7 * ema_gmc + 0.3 * gmc_ms)

                fps_count += 1
                now = time.monotonic()
                if now - fps_start >= 1.0:
                    out_fps = fps_count / (now - fps_start)
                    fps_count = 0
                    fps_start = now

                active_targets = self.engine.active_targets
                show_debug = self.engine.debug_overlay

                with self._lock:
                    self._stats.input_fps = self._reader.measured_fps
                    self._stats.output_fps = out_fps
                    self._stats.infer_ms = ema_infer
                    self._stats.gmc_ms = ema_gmc
                    self._stats.active_tracks = len(tracks)
                    self._stats.total_frames += 1
                    self._stats.dropped_frames = self._reader.dropped_frames
                    self._stats.has_template = len(active_targets) > 0
                    self._stats.target_count = len(active_targets)
                    self._stats.view_count = sum(t.view_count for t in active_targets)
                    self._stats.debug_overlay = show_debug
                    self._stats.pushing = push_enabled and (self._writer is not None)
                    self._stats.encoder_name = self._writer.encoder_name if self._writer else "preview-only"
                    self._stats.alert_count = self.alerts.total_alerts
                    if self._reader.last_error:
                        self._stats.last_error = self._reader.last_error
                    elif self._writer and self._writer.last_error:
                        self._stats.last_error = self._writer.last_error
                    elif not push_enabled:
                        self._stats.last_error = ""
                    stats_snapshot = PipelineStats(**self._stats.__dict__)

                annotated = draw_overlay(
                    frame,
                    tracks,
                    stats_snapshot,
                    targets=active_targets,
                    debug_candidates=debug_cands,
                    show_debug=show_debug,
                )

                # Evaluate structured alerts asynchronously
                self.alerts.evaluate(tracks, annotated)

                # Update dual web MJPEG previews
                self._publish_jpegs(frame, annotated)

                # Push to RTMP when enabled
                if push_enabled and self._writer is not None:
                    if not self._writer.write(annotated):
                        err = self._writer.last_error
                        self._writer = None
                        writer_retry_at = time.monotonic() + 3.0
                        with self._lock:
                            self._stats.last_error = err
        finally:
            if self._writer is not None:
                self._writer.close()
                self._writer = None
