from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse

from config import AppConfig, BASE_DIR, PROFILES_DIR
from core.engine import SharedVisionModels
from core.profile_store import TargetProfileStore
from core.types import BBox
from stream.manager import StreamTask, TaskManager
from .schemas import (
    AlertConfigRequest,
    ParamsUpdateRequest,
    ProfileLoadRequest,
    ProfileSaveRequest,
    PushStartRequest,
    StreamStartRequest,
    TargetCreateRequest,
    TargetTextPromptRequest,
    TargetToggleRequest,
    TaskCreateRequest,
)

logger = logging.getLogger(__name__)


class AppState:
    models: Optional[SharedVisionModels] = None
    tasks: Optional[TaskManager] = None
    profiles: Optional[TargetProfileStore] = None


def create_app(cfg: AppConfig) -> FastAPI:
    state = AppState()

    def _require_task(task_id: str) -> StreamTask:
        assert state.tasks is not None
        task = state.tasks.get_task(task_id)
        if task is None:
            raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
        return task

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        logger.info("Initializing SharedVisionModels & TaskManager...")
        state.models = SharedVisionModels(cfg)
        state.tasks = TaskManager(cfg, state.models)
        state.profiles = TargetProfileStore(PROFILES_DIR)
        yield
        logger.info("Shutting down all stream tasks...")
        if state.tasks is not None:
            state.tasks.shutdown_all()

    app = FastAPI(
        title="Target Find · 多路流多目标视觉追踪平台 API",
        description="示例驱动（无预设类别、无提示词）的实时无人机视觉匹配、多目标跟踪、Webhook 告警与 RTMP 重推流标准化 API。",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    web_index = BASE_DIR / "web" / "index.html"

    @app.get("/", include_in_schema=False)
    async def serve_index():
        if not web_index.exists():
            raise HTTPException(status_code=404, detail="Web UI not found.")
        return FileResponse(str(web_index))

    @app.get("/api/health", tags=["System"])
    async def health():
        assert state.tasks is not None
        return {
            "ok": True,
            "version": "2.0.0",
            "task_count": len(state.tasks.list_tasks()),
            "defaults": {
                "input_url": cfg.default_input_url,
                "output_url": cfg.default_output_url,
                "output_fps": cfg.output_fps,
            },
        }

    # =========================================================================
    # 1. Interactive Smart Segmentation (Shared MobileSAM)
    # =========================================================================
    @app.post("/api/segment/point", tags=["Segmentation"])
    async def segment_by_point(
        image: UploadFile = File(...),
        points: Optional[str] = Form(None),
        labels: Optional[str] = Form(None),
        bbox: Optional[str] = Form(None),
    ):
        assert state.models is not None
        raw = await image.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="无效的图片文件。")

        try:
            pts = json.loads(points) if points else None
            lbs = json.loads(labels) if labels else None
            box = json.loads(bbox) if bbox else None
        except json.JSONDecodeError:
            raise HTTPException(status_code=400, detail="无效的坐标 JSON 格式。")

        try:
            result = await asyncio.to_thread(state.models.segmenter.segment, img_bgr, pts, lbs, box)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Smart segmentation failed")
            raise HTTPException(status_code=500, detail=f"分割失败: {exc}")

        return {"ok": True, **result}

    # =========================================================================
    # 2. Multi-Stream Task Management
    # =========================================================================
    @app.get("/api/tasks", tags=["Tasks"])
    async def list_tasks():
        assert state.tasks is not None
        return {
            "ok": True,
            "tasks": state.tasks.list_tasks(),
            "defaults": {
                "input_url": cfg.default_input_url,
                "output_url": cfg.default_output_url,
                "output_fps": cfg.output_fps,
            },
        }

    @app.post("/api/tasks", tags=["Tasks"])
    async def create_task(req: TaskCreateRequest):
        assert state.tasks is not None
        try:
            task = state.tasks.create_task(name=req.name, task_id=req.task_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "task": task.summary(), "tasks": state.tasks.list_tasks()}

    @app.delete("/api/tasks/{task_id}", tags=["Tasks"])
    async def delete_task(task_id: str):
        assert state.tasks is not None
        try:
            ok = state.tasks.delete_task(task_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not ok:
            raise HTTPException(status_code=404, detail=f"任务不存在: {task_id}")
        return {"ok": True, "tasks": state.tasks.list_tasks()}

    @app.get("/api/tasks/{task_id}/status", tags=["Tasks"])
    async def get_task_status(task_id: str):
        task = _require_task(task_id)
        return {
            "ok": True,
            "task": task.summary(),
            "targets": task.engine.get_targets_summary(),
            "recent_alerts": task.alerts.get_events(limit=20),
        }

    @app.post("/api/tasks/{task_id}/start", tags=["Tasks"])
    async def start_task_stream(task_id: str, req: StreamStartRequest):
        task = _require_task(task_id)
        if not req.input_url.strip():
            raise HTTPException(status_code=400, detail="源流地址不能为空。")
        task.pipeline.start(
            input_url=req.input_url.strip(),
            output_url=req.output_url.strip(),
            output_fps=req.output_fps,
            enable_push=req.enable_push,
        )
        return {"ok": True, "stats": task.pipeline.get_stats().to_dict()}

    @app.post("/api/tasks/{task_id}/stop", tags=["Tasks"])
    async def stop_task_stream(task_id: str):
        task = _require_task(task_id)
        task.pipeline.stop()
        return {"ok": True, "stats": task.pipeline.get_stats().to_dict()}

    @app.post("/api/tasks/{task_id}/push/start", tags=["Tasks"])
    async def start_task_push(task_id: str, req: PushStartRequest):
        task = _require_task(task_id)
        if not task.pipeline.is_running:
            raise HTTPException(status_code=400, detail="请先启动实时分析，再开启 RTMP 推流。")
        if not req.output_url.strip():
            raise HTTPException(status_code=400, detail="推流地址不能为空。")
        task.pipeline.start_push(output_url=req.output_url.strip(), output_fps=req.output_fps)
        return {"ok": True, "stats": task.pipeline.get_stats().to_dict()}

    @app.post("/api/tasks/{task_id}/push/stop", tags=["Tasks"])
    async def stop_task_push(task_id: str):
        task = _require_task(task_id)
        task.pipeline.stop_push()
        return {"ok": True, "stats": task.pipeline.get_stats().to_dict()}

    @app.post("/api/tasks/{task_id}/params", tags=["Tasks"])
    async def update_task_params(task_id: str, req: ParamsUpdateRequest):
        task = _require_task(task_id)
        task.engine.update_params(
            sim_high_thresh=req.sim_high_thresh,
            sim_low_thresh=req.sim_low_thresh,
            yoloe_conf=req.yoloe_conf,
            detect_interval=req.detect_interval,
            color_weight=req.color_weight,
            enable_sahi_fallback=req.enable_sahi_fallback,
            debug_overlay=req.debug_overlay,
        )
        return {"ok": True, "params": task.engine.get_params()}

    # =========================================================================
    # 3. Concurrent Multi-Target Slot Management per Task
    # =========================================================================
    @app.get("/api/tasks/{task_id}/targets", tags=["Targets"])
    async def list_task_targets(task_id: str):
        task = _require_task(task_id)
        return {"ok": True, "targets": task.engine.get_targets_summary()}

    @app.post("/api/tasks/{task_id}/targets/create", tags=["Targets"])
    async def create_empty_target(task_id: str, req: TargetCreateRequest):
        """Create a named target slot before annotating its feature views."""
        task = _require_task(task_id)
        try:
            slot = task.engine.create_empty_target(req.name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"ok": True, "target_id": slot.target_id, "name": slot.name, "targets": task.engine.get_targets_summary()}

    @app.post("/api/tasks/{task_id}/targets", tags=["Targets"])
    async def add_or_append_target(
        task_id: str,
        image: UploadFile = File(...),
        name: str = Form(""),
        target_id: Optional[str] = Form(None),
        replace_all: bool = Form(False),
        x1: Optional[float] = Form(None),
        y1: Optional[float] = Form(None),
        x2: Optional[float] = Form(None),
        y2: Optional[float] = Form(None),
        polygon: Optional[str] = Form(None),
        normalized: bool = Form(True),
    ):
        """Add a new concurrent target slot, or append a new angle view to an existing target_id."""
        task = _require_task(task_id)
        raw = await image.read()
        arr = np.frombuffer(raw, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="无效的图片文件。")

        h, w = img_bgr.shape[:2]
        fg_mask: Optional[np.ndarray] = None
        bbox: Optional[BBox] = None

        if polygon:
            try:
                pts = json.loads(polygon)
            except json.JSONDecodeError:
                raise HTTPException(status_code=400, detail="无效的多边形 JSON。")
            if not isinstance(pts, list) or len(pts) < 3:
                raise HTTPException(status_code=400, detail="多边形至少需要 3 个顶点。")
            poly_px = [
                [
                    int(round(max(0, min(w - 1, float(p[0]) * w if normalized else float(p[0]))))),
                    int(round(max(0, min(h - 1, float(p[1]) * h if normalized else float(p[1]))))),
                ]
                for p in pts
            ]
            fg_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(fg_mask, np.array([poly_px], dtype=np.int32), 255)
            ys, xs = np.where(fg_mask > 0)
            if len(xs) < 16:
                raise HTTPException(status_code=400, detail="圈选轮廓面积过小。")
            bbox = BBox(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        elif x1 is not None and y1 is not None and x2 is not None and y2 is not None:
            bx1, by1, bx2, by2 = (x1 * w, y1 * h, x2 * w, y2 * h) if normalized else (x1, y1, x2, y2)
            bbox = BBox(min(bx1, bx2), min(by1, by2), max(bx1, bx2), max(by1, by2))
        else:
            raise HTTPException(status_code=400, detail="请提供 polygon 轮廓或 bbox 矩形坐标。")

        try:
            slot = await asyncio.to_thread(
                task.engine.add_or_append_target,
                img_bgr,
                bbox,
                name,
                fg_mask,
                target_id or None,
                replace_all,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Target encoding failed")
            raise HTTPException(status_code=500, detail=f"特征提取失败: {exc}")

        return {
            "ok": True,
            "target_id": slot.target_id,
            "name": slot.name,
            "view_count": slot.view_count,
            "mode": "mask" if fg_mask is not None else "bbox",
            "targets": task.engine.get_targets_summary(),
        }

    @app.patch("/api/tasks/{task_id}/targets/{target_id}", tags=["Targets"])
    async def toggle_task_target(task_id: str, target_id: str, req: TargetToggleRequest):
        task = _require_task(task_id)
        if not task.engine.toggle_target(target_id, req.enabled):
            raise HTTPException(status_code=404, detail="目标不存在。")
        return {"ok": True, "targets": task.engine.get_targets_summary()}

    @app.post("/api/tasks/{task_id}/targets/{target_id}/text", tags=["Targets"])
    async def set_task_target_text(task_id: str, target_id: str, req: TargetTextPromptRequest):
        """Set or clear open-vocabulary English text prompt(s) on a target slot."""
        task = _require_task(task_id)
        try:
            slot = await asyncio.to_thread(task.engine.set_target_text_prompt, target_id, req.text_prompt)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Text prompt encoding failed")
            raise HTTPException(status_code=500, detail=f"文本编码失败: {exc}")
        return {
            "ok": True,
            "target_id": slot.target_id,
            "text_prompt": slot.text_prompt,
            "prompt_mode": slot.prompt_mode,
            "targets": task.engine.get_targets_summary(),
        }

    @app.delete("/api/tasks/{task_id}/targets/{target_id}", tags=["Targets"])
    async def delete_task_target(task_id: str, target_id: str):
        task = _require_task(task_id)
        task.engine.remove_target(target_id)
        return {"ok": True, "targets": task.engine.get_targets_summary()}

    @app.delete("/api/tasks/{task_id}/targets/{target_id}/views/{view_id}", tags=["Targets"])
    async def delete_task_target_view(task_id: str, target_id: str, view_id: str):
        task = _require_task(task_id)
        task.engine.remove_target_view(target_id, view_id)
        return {"ok": True, "targets": task.engine.get_targets_summary()}

    @app.delete("/api/tasks/{task_id}/targets", tags=["Targets"])
    async def clear_task_targets(task_id: str):
        task = _require_task(task_id)
        task.engine.clear_all_targets()
        return {"ok": True, "targets": []}

    # =========================================================================
    # 4. Persistent Target Profile Library (Global across tasks)
    # =========================================================================
    @app.get("/api/profiles", tags=["Profiles"])
    async def list_profiles(q: str = ""):
        assert state.profiles is not None
        if q.strip():
            items = state.profiles.search_similar(q.strip())
        else:
            items = state.profiles.list_profiles()
        return {"ok": True, "profiles": items}

    @app.get("/api/profiles/search", tags=["Profiles"])
    async def search_similar_profiles(q: str = ""):
        assert state.profiles is not None
        return {"ok": True, "matches": state.profiles.search_similar(q)}

    @app.post("/api/profiles", tags=["Profiles"])
    async def save_profile(req: ProfileSaveRequest):
        assert state.profiles is not None
        task = _require_task(req.task_id)
        _, views, text_prompt, text_pe = task.engine.export_target_data(req.target_id)
        params = task.engine.get_params()
        try:
            summary = await asyncio.to_thread(
                state.profiles.save_profile, req.name, views, params, text_prompt, text_pe
            )
            if req.target_id:
                task.engine.bind_target_to_profile(req.target_id, summary["profile_id"], summary["name"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "ok": True,
            "profile": summary,
            "profiles": state.profiles.list_profiles(),
            "targets": task.engine.get_targets_summary(),
        }

    @app.post("/api/profiles/{profile_id}/append", tags=["Profiles"])
    async def append_target_views_to_profile(profile_id: str, req: ProfileSaveRequest):
        """Merge feature views from a custom target slot into an existing profile."""
        assert state.profiles is not None
        task = _require_task(req.task_id)
        _, views = task.engine.export_target_views(req.target_id)
        try:
            summary = await asyncio.to_thread(state.profiles.append_views_to_profile, profile_id, views)
            if req.target_id:
                task.engine.bind_target_to_profile(req.target_id, profile_id, summary["name"])
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {
            "ok": True,
            "profile": summary,
            "profiles": state.profiles.list_profiles(),
            "targets": task.engine.get_targets_summary(),
        }

    @app.post("/api/tasks/{task_id}/profiles/{profile_id}/load", tags=["Profiles"])
    async def load_profile_into_task(task_id: str, profile_id: str, req: ProfileLoadRequest = ProfileLoadRequest()):
        assert state.profiles is not None
        task = _require_task(task_id)
        try:
            name, views, params, text_prompt, text_pe = await asyncio.to_thread(
                state.profiles.load_profile, profile_id, cfg.device
            )
            slot = await asyncio.to_thread(
                task.engine.load_profile_as_target,
                name,
                views,
                params,
                req.replace_all,
                profile_id,
                text_prompt,
                text_pe,
            )
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            logger.exception("Failed to load profile %s", profile_id)
            raise HTTPException(status_code=500, detail=f"加载档案失败: {exc}")

        return {
            "ok": True,
            "target_id": slot.target_id,
            "name": slot.name,
            "targets": task.engine.get_targets_summary(),
            "params": task.engine.get_params(),
        }

    @app.delete("/api/profiles/{profile_id}", tags=["Profiles"])
    async def delete_profile(profile_id: str):
        assert state.profiles is not None
        state.profiles.delete_profile(profile_id)
        return {"ok": True, "profiles": state.profiles.list_profiles()}

    @app.delete("/api/profiles/{profile_id}/views/{view_id}", tags=["Profiles"])
    async def delete_profile_view(profile_id: str, view_id: str):
        assert state.profiles is not None
        try:
            await asyncio.to_thread(state.profiles.delete_profile_view, profile_id, view_id)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return {"ok": True, "profiles": state.profiles.list_profiles()}

    # =========================================================================
    # 5. Webhook Alerts & Structured Events per Task
    # =========================================================================
    @app.get("/api/tasks/{task_id}/alerts/config", tags=["Alerts"])
    async def get_alert_config(task_id: str):
        task = _require_task(task_id)
        return {"ok": True, "config": task.alerts.get_config()}

    @app.post("/api/tasks/{task_id}/alerts/config", tags=["Alerts"])
    async def update_alert_config(task_id: str, req: AlertConfigRequest):
        task = _require_task(task_id)
        updated = task.alerts.update_config(
            enabled=req.enabled,
            webhook_url=req.webhook_url,
            cooldown_sec=req.cooldown_sec,
            dwell_sec=req.dwell_sec,
            include_snapshot=req.include_snapshot,
            events=req.events,
        )
        return {"ok": True, "config": updated}

    @app.get("/api/tasks/{task_id}/alerts/events", tags=["Alerts"])
    async def get_alert_events(task_id: str, limit: int = 30):
        task = _require_task(task_id)
        return {"ok": True, "events": task.alerts.get_events(limit=limit)}

    @app.post("/api/tasks/{task_id}/alerts/test", tags=["Alerts"])
    async def test_alert_webhook(task_id: str):
        task = _require_task(task_id)
        ok, detail = await asyncio.to_thread(task.alerts.send_test_webhook)
        if not ok:
            raise HTTPException(status_code=400, detail=detail)
        return {"ok": True, "detail": detail, "events": task.alerts.get_events(limit=20)}

    # =========================================================================
    # 6. Dual-View MJPEG Streams (AI & Raw), Snapshot & WebSocket Telemetry
    # =========================================================================
    def _mjpeg_response(wait_fn):
        async def frame_generator():
            last_seq = -1
            while True:
                jpeg, seq = await asyncio.to_thread(wait_fn, last_seq, 1.0)
                if jpeg is not None and seq != last_seq:
                    last_seq = seq
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                else:
                    await asyncio.sleep(0.05)

        return StreamingResponse(frame_generator(), media_type="multipart/x-mixed-replace; boundary=frame")

    @app.get("/api/tasks/{task_id}/preview/ai", tags=["Preview"])
    async def preview_ai(task_id: str):
        task = _require_task(task_id)
        return _mjpeg_response(task.pipeline.wait_next_ai_jpeg)

    @app.get("/api/tasks/{task_id}/preview/raw", tags=["Preview"])
    async def preview_raw(task_id: str):
        task = _require_task(task_id)
        return _mjpeg_response(task.pipeline.wait_next_raw_jpeg)

    @app.get("/api/tasks/{task_id}/snapshot", tags=["Preview"])
    async def task_snapshot(task_id: str):
        task = _require_task(task_id)
        jpg = await asyncio.to_thread(task.pipeline.get_latest_raw_jpeg)
        if jpg is None:
            raise HTTPException(status_code=400, detail="当前暂无直播画面，请先启动实时分析。")
        return Response(content=jpg, media_type="image/jpeg")

    @app.websocket("/ws/tasks/{task_id}/stats")
    async def ws_task_stats(ws: WebSocket, task_id: str):
        await ws.accept()
        assert state.tasks is not None
        try:
            while True:
                task = state.tasks.get_task(task_id)
                if task is None:
                    await ws.close(code=1008)
                    return
                await ws.send_json(
                    {
                        "stats": task.pipeline.get_stats().to_dict(),
                        "recent_alerts": task.alerts.get_events(limit=8),
                    }
                )
                await asyncio.sleep(0.5)
        except WebSocketDisconnect:
            pass

    return app
