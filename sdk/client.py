from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import requests


class TargetFindClient:
    """Standard Python SDK for integrating with Target Find multi-stream visual tracking server.

    Example:
        client = TargetFindClient("http://127.0.0.1:8000")
        task = client.create_task("东门无人机")
        tid = task["task_id"]
        client.add_target(tid, "car.jpg", name="白色越野车", bbox=(0.2, 0.3, 0.6, 0.7))
        client.configure_webhook(tid, enabled=True, webhook_url="http://my-server/hook")
        client.start_stream(tid, input_url="rtmp://127.0.0.1:1935/live/raw")
    """

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()

    def _url(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _json(self, resp: requests.Response) -> dict:
        resp.raise_for_status()
        return resp.json()

    # --- Health & Tasks ---
    def health(self) -> dict:
        return self._json(self._session.get(self._url("/api/health"), timeout=self.timeout))

    def list_tasks(self) -> list[dict]:
        return self._json(self._session.get(self._url("/api/tasks"), timeout=self.timeout))["tasks"]

    def create_task(self, name: str = "", task_id: Optional[str] = None) -> dict:
        payload = {"name": name}
        if task_id:
            payload["task_id"] = task_id
        return self._json(self._session.post(self._url("/api/tasks"), json=payload, timeout=self.timeout))["task"]

    def delete_task(self, task_id: str) -> dict:
        return self._json(self._session.delete(self._url(f"/api/tasks/{task_id}"), timeout=self.timeout))

    def get_task_status(self, task_id: str = "default") -> dict:
        return self._json(self._session.get(self._url(f"/api/tasks/{task_id}/status"), timeout=self.timeout))

    # --- Stream & RTMP Push ---
    def start_stream(
        self,
        task_id: str = "default",
        input_url: str = "",
        output_url: str = "",
        output_fps: int = 25,
        enable_push: bool = False,
    ) -> dict:
        payload = {
            "input_url": input_url,
            "output_url": output_url,
            "output_fps": output_fps,
            "enable_push": enable_push,
        }
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/start"), json=payload, timeout=self.timeout))

    def stop_stream(self, task_id: str = "default") -> dict:
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/stop"), timeout=self.timeout))

    def start_push(self, task_id: str = "default", output_url: str = "", output_fps: int = 25) -> dict:
        payload = {"output_url": output_url, "output_fps": output_fps}
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/push/start"), json=payload, timeout=self.timeout))

    def stop_push(self, task_id: str = "default") -> dict:
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/push/stop"), timeout=self.timeout))

    def update_params(self, task_id: str = "default", **params) -> dict:
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/params"), json=params, timeout=self.timeout))

    # --- Multi-Target Management ---
    def list_targets(self, task_id: str = "default") -> list[dict]:
        return self._json(self._session.get(self._url(f"/api/tasks/{task_id}/targets"), timeout=self.timeout))["targets"]

    def add_target(
        self,
        task_id: str,
        image_path: str | Path,
        name: str = "目标",
        bbox: Optional[tuple[float, float, float, float]] = None,
        polygon: Optional[list[list[float]]] = None,
        normalized: bool = True,
        target_id: Optional[str] = None,
        replace_all: bool = False,
    ) -> dict:
        data: dict = {
            "name": name,
            "normalized": "true" if normalized else "false",
            "replace_all": "true" if replace_all else "false",
        }
        if target_id:
            data["target_id"] = target_id
        if polygon is not None:
            data["polygon"] = json.dumps(polygon)
        elif bbox is not None:
            data["x1"], data["y1"], data["x2"], data["y2"] = [str(v) for v in bbox]
        else:
            raise ValueError("Must provide either polygon or bbox.")

        path = Path(image_path)
        with path.open("rb") as f:
            files = {"image": (path.name, f, "image/jpeg")}
            return self._json(
                self._session.post(self._url(f"/api/tasks/{task_id}/targets"), files=files, data=data, timeout=self.timeout)
            )

    def delete_target(self, task_id: str, target_id: str) -> dict:
        return self._json(
            self._session.delete(self._url(f"/api/tasks/{task_id}/targets/{target_id}"), timeout=self.timeout)
        )

    # --- Profiles ---
    def list_profiles(self) -> list[dict]:
        return self._json(self._session.get(self._url("/api/profiles"), timeout=self.timeout))["profiles"]

    def save_profile(self, name: str, task_id: str = "default", target_id: Optional[str] = None) -> dict:
        return self._json(
            self._session.post(
                self._url("/api/profiles"),
                json={"name": name, "task_id": task_id, "target_id": target_id},
                timeout=self.timeout,
            )
        )

    def load_profile(self, task_id: str, profile_id: str, replace_all: bool = False) -> dict:
        return self._json(
            self._session.post(
                self._url(f"/api/tasks/{task_id}/profiles/{profile_id}/load"),
                json={"replace_all": replace_all},
                timeout=self.timeout,
            )
        )

    # --- Webhook Alerts ---
    def configure_webhook(
        self,
        task_id: str = "default",
        enabled: bool = True,
        webhook_url: str = "",
        cooldown_sec: float = 5.0,
        dwell_sec: float = 3.0,
        include_snapshot: bool = True,
        events: Optional[list[str]] = None,
    ) -> dict:
        payload = {
            "enabled": enabled,
            "webhook_url": webhook_url,
            "cooldown_sec": cooldown_sec,
            "dwell_sec": dwell_sec,
            "include_snapshot": include_snapshot,
        }
        if events is not None:
            payload["events"] = events
        return self._json(
            self._session.post(self._url(f"/api/tasks/{task_id}/alerts/config"), json=payload, timeout=self.timeout)
        )

    def get_alert_events(self, task_id: str = "default", limit: int = 30) -> list[dict]:
        return self._json(
            self._session.get(self._url(f"/api/tasks/{task_id}/alerts/events"), params={"limit": limit}, timeout=self.timeout)
        )["events"]

    def test_webhook(self, task_id: str = "default") -> dict:
        return self._json(self._session.post(self._url(f"/api/tasks/{task_id}/alerts/test"), timeout=self.timeout))
