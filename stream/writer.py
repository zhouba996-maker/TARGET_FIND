from __future__ import annotations

import logging
import shutil
import subprocess
import threading
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


class FFmpegStreamWriter:
    """Non-blocking low-latency FFmpeg subprocess publisher for RTMP streams or local MP4 files.

    Uses a dedicated background writer thread with latest-frame overwrite semantics so
    transient RTMP network stalls never block the main GPU inference loop.
    Automatically tries NVIDIA h264_nvenc hardware encoding first, then falls back to libx264.
    """

    def __init__(
        self,
        output_url: str,
        width: int,
        height: int,
        fps: int = 25,
        bitrate: str = "3500k",
        prefer_nvenc: bool = True,
    ):
        self.output_url = output_url
        self.width = width
        self.height = height
        self.fps = max(1, int(fps))
        self.bitrate = bitrate
        self.prefer_nvenc = prefer_nvenc

        self._proc: Optional[subprocess.Popen] = None
        self.encoder_name: str = ""
        self.last_error: str = ""

        # Async non-blocking write queue (latest-frame overwrite)
        self._cond = threading.Condition()
        self._pending_frame: Optional[np.ndarray] = None
        self._stop_event = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        self._alive: bool = False

    @staticmethod
    def _has_nvenc(ffmpeg_bin: str) -> bool:
        try:
            res = subprocess.run(
                [ffmpeg_bin, "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            return "h264_nvenc" in res.stdout
        except Exception:
            return False

    def _build_command(self, ffmpeg_bin: str, use_nvenc: bool) -> list[str]:
        is_rtmp = self.output_url.startswith(("rtmp://", "rtmps://"))
        gop = str(self.fps)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
        ]

        if use_nvenc:
            cmd += [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p1",
                "-tune",
                "ull",
                "-rc",
                "cbr",
                "-b:v",
                self.bitrate,
                "-maxrate",
                self.bitrate,
                "-bufsize",
                self.bitrate,
                "-g",
                gop,
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]
        else:
            cmd += [
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-tune",
                "zerolatency",
                "-b:v",
                self.bitrate,
                "-maxrate",
                self.bitrate,
                "-bufsize",
                self.bitrate,
                "-g",
                gop,
                "-bf",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]

        if is_rtmp:
            cmd += ["-f", "flv", self.output_url]
        else:
            cmd += ["-movflags", "+faststart", self.output_url]
        return cmd

    def open(self) -> bool:
        if not self.output_url:
            return False
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.last_error = "ffmpeg executable not found in PATH."
            logger.error(self.last_error)
            return False

        candidates = []
        if self.prefer_nvenc and self._has_nvenc(ffmpeg_bin):
            candidates.append(True)
        candidates.append(False)

        for use_nvenc in candidates:
            cmd = self._build_command(ffmpeg_bin, use_nvenc)
            enc = "h264_nvenc" if use_nvenc else "libx264"
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
                self._proc = proc
                self.encoder_name = enc
                self.last_error = ""
                self._stop_event.clear()
                self._alive = True
                self._writer_thread = threading.Thread(
                    target=self._write_loop,
                    name="FFmpegAsyncWriter",
                    daemon=True,
                )
                self._writer_thread.start()
                logger.info(
                    "FFmpeg async writer started (%s -> %s, %dx%d@%dfps)",
                    enc,
                    self.output_url,
                    self.width,
                    self.height,
                    self.fps,
                )
                return True
            except Exception as exc:
                self.last_error = f"Failed to launch ffmpeg ({enc}): {exc}"
                logger.warning(self.last_error)

        return False

    def _write_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cond:
                while self._pending_frame is None and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    break
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue
            proc = self._proc
            if proc is None or proc.stdin is None or proc.poll() is not None:
                err = ""
                if proc is not None and proc.stderr is not None:
                    try:
                        err = proc.stderr.read().decode("utf-8", errors="ignore").strip()
                    except Exception:
                        pass
                self.last_error = f"FFmpeg exited ({proc.returncode if proc else -1}): {err}"
                logger.warning(self.last_error)
                self._alive = False
                break
            try:
                proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError) as exc:
                self.last_error = f"FFmpeg pipe error: {exc}"
                logger.warning(self.last_error)
                self._alive = False
                break

    def write(self, frame_bgr: np.ndarray) -> bool:
        """Non-blocking enqueue of latest annotated frame for FFmpeg encoding."""
        if not self._alive or self._proc is None:
            return False
        with self._cond:
            self._pending_frame = frame_bgr
            self._cond.notify()
        return True

    def close(self) -> None:
        self._stop_event.set()
        self._alive = False
        with self._cond:
            self._pending_frame = None
            self._cond.notify_all()
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=2.0)
            self._writer_thread = None
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
