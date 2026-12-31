from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class LatestFrameReader:
    """Background video/RTMP/RTSP reader that always keeps only the newest frame.

    Prevents latency accumulation when downstream AI inference fluctuates.
    Supports local video files with automatic looping for offline testing.
    """

    def __init__(self, source_url: str, reconnect_delay: float = 2.0):
        self.source_url = source_url
        self.reconnect_delay = reconnect_delay
        self._is_file = os.path.isfile(source_url)

        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_seq: int = 0
        self._latest_ts: float = 0.0

        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.width: int = 0
        self.height: int = 0
        self.source_fps: float = 25.0
        self.measured_fps: float = 0.0
        self.dropped_frames: int = 0
        self.last_error: str = ""
        self._last_consumed_seq: int = 0

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="LatestFrameReader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def read_latest(self, last_seq: int = -1) -> tuple[Optional[np.ndarray], int, float]:
        """Return (frame, seq, timestamp) if newer than last_seq, else (None, last_seq, 0.0)."""
        with self._lock:
            if self._latest_frame is None or self._latest_seq == last_seq:
                return None, last_seq, 0.0
            if self._last_consumed_seq > 0 and self._latest_seq - self._last_consumed_seq > 1:
                self.dropped_frames += self._latest_seq - self._last_consumed_seq - 1
            self._last_consumed_seq = self._latest_seq
            # Return immutable reference directly (cap.read allocates a fresh buffer per frame)
            return self._latest_frame, self._latest_seq, self._latest_ts

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        # Reduce internal FFmpeg buffer to minimize live stream latency
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")
        cap = cv2.VideoCapture(self.source_url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.source_url)
        if not cap.isOpened():
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if w > 0 and h > 0:
            self.width, self.height = w, h
        if 1.0 <= fps <= 120.0:
            self.source_fps = fps
        return cap

    def _loop(self) -> None:
        fps_window_start = time.monotonic()
        fps_frames = 0

        while not self._stop_event.is_set():
            cap = self._open_capture()
            if cap is None:
                self.last_error = f"Cannot open stream: {self.source_url}"
                logger.warning("%s (retrying in %.1fs)", self.last_error, self.reconnect_delay)
                time.sleep(self.reconnect_delay)
                continue

            self.last_error = ""
            logger.info(
                "Connected to source %s (%dx%d @ %.1ffps)",
                self.source_url,
                self.width,
                self.height,
                self.source_fps,
            )
            frame_interval = 1.0 / max(self.source_fps, 1.0)

            try:
                while not self._stop_event.is_set():
                    t0 = time.monotonic()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        if self._is_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        self.last_error = "Stream read failed, reconnecting..."
                        logger.warning(self.last_error)
                        break

                    if self.width == 0 or self.height == 0:
                        self.height, self.width = frame.shape[:2]

                    now = time.monotonic()
                    with self._lock:
                        self._latest_frame = frame
                        self._latest_seq += 1
                        self._latest_ts = now

                    fps_frames += 1
                    elapsed = now - fps_window_start
                    if elapsed >= 1.0:
                        self.measured_fps = fps_frames / elapsed
                        fps_frames = 0
                        fps_window_start = now

                    # Pace local file playback to real-time FPS
                    if self._is_file:
                        dt = time.monotonic() - t0
                        sleep_time = frame_interval - dt
                        if sleep_time > 0.001:
                            time.sleep(sleep_time)
            finally:
                cap.release()

            if not self._stop_event.is_set() and not self._is_file:
                time.sleep(self.reconnect_delay)
