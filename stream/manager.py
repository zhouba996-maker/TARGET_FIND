from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass
from typing import Optional

from config import AppConfig
from core.alerts import AlertManager
from core.engine import SharedVisionModels, VisualTargetEngine
from .pipeline import LiveStreamPipeline

logger = logging.getLogger(__name__)
MAX_CONCURRENT_TASKS = 8


@dataclass
class StreamTask:
    task_id: str
    name: str
    engine: VisualTargetEngine
    alerts: AlertManager
    pipeline: LiveStreamPipeline

    def summary(self) -> dict:
        return {
            "task_id": self.task_id,
            "name": self.name,
            "stats": self.pipeline.get_stats().to_dict(),
            "params": self.engine.get_params(),
            "alerts": self.alerts.get_config(),
        }


class TaskManager:
    """Manages multiple concurrent live stream analysis tasks sharing one GPU model pool."""

    def __init__(self, cfg: AppConfig, models: SharedVisionModels):
        self.cfg = cfg
        self.models = models
        self._lock = threading.RLock()
        self._tasks: dict[str, StreamTask] = {}

        # Always provision a default task out of the box
        self.create_task(name="无人机主通道", task_id="default")

    def create_task(self, name: str = "", task_id: Optional[str] = None) -> StreamTask:
        with self._lock:
            if len(self._tasks) >= MAX_CONCURRENT_TASKS:
                raise ValueError(f"最多同时管理 {MAX_CONCURRENT_TASKS} 路直播流任务。")
            tid = task_id or f"stream_{uuid.uuid4().hex[:6]}"
            if tid in self._tasks:
                raise ValueError(f"任务 ID 已存在: {tid}")
            tname = name.strip() or f"直播通道 {len(self._tasks) + 1}"
            engine = VisualTargetEngine(self.cfg, models=self.models)
            alerts = AlertManager(task_id=tid, task_name=tname)
            pipeline = LiveStreamPipeline(
                task_id=tid,
                task_name=tname,
                engine=engine,
                alerts=alerts,
                cfg=self.cfg,
            )
            task = StreamTask(task_id=tid, name=tname, engine=engine, alerts=alerts, pipeline=pipeline)
            self._tasks[tid] = task
            logger.info("Created stream task [%s] '%s'", tid, tname)
            return task

    def get_task(self, task_id: str) -> Optional[StreamTask]:
        with self._lock:
            return self._tasks.get(task_id)

    def list_tasks(self) -> list[dict]:
        with self._lock:
            return [t.summary() for t in self._tasks.values()]

    def delete_task(self, task_id: str) -> bool:
        with self._lock:
            if task_id == "default" and len(self._tasks) <= 1:
                raise ValueError("至少需要保留一个直播流任务。")
            task = self._tasks.pop(task_id, None)
            if task is None:
                return False
            task.pipeline.stop()
            task.alerts.stop()
            logger.info("Deleted stream task [%s]", task_id)
            return True

    def shutdown_all(self) -> None:
        with self._lock:
            for task in self._tasks.values():
                task.pipeline.stop()
                task.alerts.stop()
