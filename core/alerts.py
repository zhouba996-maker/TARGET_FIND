from __future__ import annotations

import base64
import logging
import queue
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
import requests

from core.types import TrackedObject

logger = logging.getLogger(__name__)


@dataclass
class AlertConfig:
    enabled: bool = False
    webhook_url: str = ""
    cooldown_sec: float = 5.0
    dwell_sec: float = 3.0
    include_snapshot: bool = True
    events: list[str] = field(default_factory=lambda: ["target_appeared", "target_dwelling", "target_lost"])

    def to_dict(self) -> dict:
        return {
            "enabled": self.enabled,
            "webhook_url": self.webhook_url,
            "cooldown_sec": self.cooldown_sec,
            "dwell_sec": self.dwell_sec,
            "include_snapshot": self.include_snapshot,
            "events": list(self.events),
        }


@dataclass
class _TrackAlertState:
    target_id: str
    target_name: str
    track_id: int
    first_seen: float
    last_seen: float
    dwell_triggered: bool = False
    last_bbox: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_score: float = 0.0


class AlertManager:
    """Asynchronous structured event detector and Webhook dispatcher per stream task.

    Tracks target appearance, dwell duration, and departure without ever blocking
    the real-time video inference loop.
    """

    def __init__(self, task_id: str, task_name: str):
        self.task_id = task_id
        self.task_name = task_name
        self._lock = threading.Lock()
        self._cfg = AlertConfig()

        self._active_states: dict[tuple[str, int], _TrackAlertState] = {}
        self._last_event_ts: dict[tuple[str, str], float] = {}
        self._history: deque[dict] = deque(maxlen=60)
        self._total_alerts: int = 0

        self._send_queue: queue.Queue[Optional[tuple[str, dict]]] = queue.Queue(maxsize=64)
        self._stop_event = threading.Event()
        self._worker = threading.Thread(target=self._dispatch_loop, name=f"AlertWorker-{task_id}", daemon=True)
        self._worker.start()

    @property
    def total_alerts(self) -> int:
        with self._lock:
            return self._total_alerts

    def get_config(self) -> dict:
        with self._lock:
            return self._cfg.to_dict()

    def update_config(
        self,
        enabled: Optional[bool] = None,
        webhook_url: Optional[str] = None,
        cooldown_sec: Optional[float] = None,
        dwell_sec: Optional[float] = None,
        include_snapshot: Optional[bool] = None,
        events: Optional[list[str]] = None,
    ) -> dict:
        with self._lock:
            if enabled is not None:
                self._cfg.enabled = bool(enabled)
            if webhook_url is not None:
                self._cfg.webhook_url = webhook_url.strip()
            if cooldown_sec is not None:
                self._cfg.cooldown_sec = max(0.5, float(cooldown_sec))
            if dwell_sec is not None:
                self._cfg.dwell_sec = max(0.5, float(dwell_sec))
            if include_snapshot is not None:
                self._cfg.include_snapshot = bool(include_snapshot)
            if events is not None:
                self._cfg.events = list(events)
            return self._cfg.to_dict()

    def get_events(self, limit: int = 30) -> list[dict]:
        with self._lock:
            return list(self._history)[:limit]

    def reset_tracking_state(self) -> None:
        with self._lock:
            self._active_states.clear()

    def stop(self) -> None:
        self._stop_event.set()
        try:
            self._send_queue.put_nowait(None)
        except queue.Full:
            pass

    def evaluate(self, tracks: list[TrackedObject], annotated_bgr: Optional[np.ndarray] = None) -> None:
        """Evaluate current frame's tracked objects and emit structured alert events."""
        now = time.time()
        to_emit: list[tuple[dict, bool, str]] = []

        with self._lock:
            cfg = AlertConfig(**self._cfg.__dict__)
            seen_keys: set[tuple[str, int]] = set()

            for trk in tracks:
                if trk.state != "CONFIRMED":
                    continue
                key = (trk.target_id, trk.track_id)
                seen_keys.add(key)

                st = self._active_states.get(key)
                if st is None:
                    st = _TrackAlertState(
                        target_id=trk.target_id,
                        target_name=trk.target_name,
                        track_id=trk.track_id,
                        first_seen=now,
                        last_seen=now,
                        last_bbox=trk.bbox.as_xyxy(),
                        last_score=trk.score,
                    )
                    self._active_states[key] = st
                    if "target_appeared" in cfg.events and self._check_cooldown_locked(trk.target_id, "target_appeared", now, cfg.cooldown_sec):
                        to_emit.append((self._build_event("target_appeared", st, 0.0), cfg.include_snapshot, cfg.webhook_url if cfg.enabled else ""))
                else:
                    st.last_seen = now
                    st.last_bbox = trk.bbox.as_xyxy()
                    st.last_score = trk.score
                    dwell = now - st.first_seen
                    if (
                        not st.dwell_triggered
                        and dwell >= cfg.dwell_sec
                        and "target_dwelling" in cfg.events
                        and self._check_cooldown_locked(trk.target_id, "target_dwelling", now, cfg.cooldown_sec)
                    ):
                        st.dwell_triggered = True
                        to_emit.append((self._build_event("target_dwelling", st, dwell), cfg.include_snapshot, cfg.webhook_url if cfg.enabled else ""))

            # Detect departed tracks (unseen for > 1.5s)
            departed = [k for k, st in self._active_states.items() if k not in seen_keys and (now - st.last_seen) >= 1.5]
            for key in departed:
                st = self._active_states.pop(key)
                if "target_lost" in cfg.events and self._check_cooldown_locked(st.target_id, "target_lost", now, cfg.cooldown_sec):
                    dwell = max(0.0, st.last_seen - st.first_seen)
                    to_emit.append((self._build_event("target_lost", st, dwell), False, cfg.webhook_url if cfg.enabled else ""))

        if not to_emit:
            return

        snap_b64 = ""
        if annotated_bgr is not None and any(need_snap for _, need_snap, _ in to_emit):
            h, w = annotated_bgr.shape[:2]
            scale = min(640.0 / max(w, 1), 1.0)
            small = cv2.resize(annotated_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            if ok:
                snap_b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        for ev, need_snap, url in to_emit:
            payload = dict(ev)
            if need_snap and snap_b64:
                payload["snapshot_base64"] = snap_b64
            with self._lock:
                self._total_alerts += 1
                self._history.appendleft(ev)
            if url:
                try:
                    self._send_queue.put_nowait((url, payload))
                except queue.Full:
                    logger.warning("Alert webhook queue full, dropping event %s", ev["event_id"])

    def send_test_webhook(self) -> tuple[bool, str]:
        """Synchronously send a test payload to verify Webhook connectivity."""
        with self._lock:
            url = self._cfg.webhook_url
        if not url:
            return False, "请先填写 Webhook URL。"

        payload = {
            "event_id": uuid.uuid4().hex[:10],
            "event_type": "webhook_test",
            "task_id": self.task_id,
            "task_name": self.task_name,
            "target_id": "test",
            "target_name": "测试目标",
            "track_id": 0,
            "score": 0.99,
            "dwell_sec": 0.0,
            "bbox": [100, 100, 220, 200],
            "timestamp": time.time(),
            "message": "Target Find Webhook 连通性测试成功",
        }
        try:
            resp = requests.post(url, json=payload, timeout=5)
            ok = 200 <= resp.status_code < 300
            ev = dict(payload)
            ev["webhook_status"] = resp.status_code
            with self._lock:
                self._history.appendleft(ev)
            return ok, f"HTTP {resp.status_code}: {resp.text[:120]}"
        except Exception as exc:
            return False, f"请求失败: {exc}"

    def _check_cooldown_locked(self, target_id: str, event_type: str, now: float, cooldown: float) -> bool:
        k = (target_id, event_type)
        last = self._last_event_ts.get(k, 0.0)
        if now - last < cooldown:
            return False
        self._last_event_ts[k] = now
        return True

    def _build_event(self, event_type: str, st: _TrackAlertState, dwell_sec: float) -> dict:
        return {
            "event_id": uuid.uuid4().hex[:10],
            "event_type": event_type,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "target_id": st.target_id,
            "target_name": st.target_name,
            "track_id": st.track_id,
            "score": round(float(st.last_score), 3),
            "dwell_sec": round(float(dwell_sec), 2),
            "bbox": [round(float(v), 1) for v in st.last_bbox],
            "timestamp": time.time(),
            "webhook_status": "queued" if (self._cfg.enabled and self._cfg.webhook_url) else "local-only",
        }

    def _dispatch_loop(self) -> None:
        while not self._stop_event.is_set():
            item = self._send_queue.get()
            if item is None:
                break
            url, payload = item
            try:
                resp = requests.post(url, json=payload, timeout=5)
                status = f"HTTP {resp.status_code}"
                logger.info("Webhook delivered (%s) -> %s [%s]", payload["event_type"], url, status)
            except Exception as exc:
                status = f"ERR: {exc}"
                logger.warning("Webhook delivery failed -> %s: %s", url, exc)

            # Update delivery status in history
            eid = payload.get("event_id")
            with self._lock:
                for h in self._history:
                    if h.get("event_id") == eid:
                        h["webhook_status"] = status
                        break
