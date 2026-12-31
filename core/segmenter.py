from __future__ import annotations

import logging
import threading
from typing import Optional

import cv2
import numpy as np
import torch

logger = logging.getLogger(__name__)


class ClickTargetSegmenter:
    """Interactive click-or-box to segment helper powered by Ultralytics MobileSAM.

    Supports:
    - Point prompts (positive/negative clicks)
    - Rough box prompt (drag a loose box -> SAM extracts the complete, tight object contour)
    Simplifies the resulting mask into a clean, sparse editable polygon (8-16 vertices)
    so users can easily drag vertices without clutter.
    """

    def __init__(self, weights_path: str, device: str = "cuda:0"):
        self.weights_path = weights_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self._lock = threading.Lock()
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from ultralytics import SAM

        logger.info("Loading MobileSAM (%s) on %s...", self.weights_path, self.device)
        self._model = SAM(self.weights_path)
        logger.info("MobileSAM ready.")

    def segment(
        self,
        img_bgr: np.ndarray,
        points_norm: Optional[list[list[float]]] = None,
        labels: Optional[list[int]] = None,
        bbox_norm: Optional[list[float]] = None,
        target_max_vertices: int = 16,
    ) -> dict:
        """Segment target from point prompts and/or a rough bounding box."""
        has_pts = bool(points_norm and labels and len(points_norm) == len(labels))
        has_box = bool(bbox_norm and len(bbox_norm) == 4)
        if not has_pts and not has_box:
            raise ValueError("请提供点击坐标或粗选框区域。")

        h, w = img_bgr.shape[:2]
        kwargs: dict = {"device": self.device, "verbose": False}

        pts_px: list[list[float]] = []
        if has_pts:
            assert points_norm is not None and labels is not None
            pts_px = [
                [
                    float(max(0, min(w - 1, p[0] * w))),
                    float(max(0, min(h - 1, p[1] * h))),
                ]
                for p in points_norm
            ]
            kwargs["points"] = pts_px
            kwargs["labels"] = [int(lb) for lb in labels]

        if has_box:
            assert bbox_norm is not None
            x1 = float(max(0, min(w - 1, min(bbox_norm[0], bbox_norm[2]) * w)))
            y1 = float(max(0, min(h - 1, min(bbox_norm[1], bbox_norm[3]) * h)))
            x2 = float(max(x1 + 2, min(w, max(bbox_norm[0], bbox_norm[2]) * w)))
            y2 = float(max(y1 + 2, min(h, max(bbox_norm[1], bbox_norm[3]) * h)))
            kwargs["bboxes"] = [[x1, y1, x2, y2]]

        with self._lock:
            self._ensure_loaded()
            results = self._model.predict(img_bgr, **kwargs)

        if not results or results[0].masks is None or len(results[0].masks.data) == 0:
            raise ValueError("未能在选定位置分割出有效目标，建议直接拖拽粗框自动抠图。")

        masks_np = results[0].masks.data.detach().cpu().numpy()
        # If multiple masks are returned, prefer the most complete non-full-frame mask
        best_mask = masks_np[0]
        if len(masks_np) > 1:
            img_area = masks_np.shape[1] * masks_np.shape[2]
            candidates = [m for m in masks_np if (m > 0.5).sum() < img_area * 0.85]
            if candidates:
                best_mask = max(candidates, key=lambda m: float((m > 0.5).sum()))

        mask_u8 = (best_mask > 0.5).astype(np.uint8) * 255
        if mask_u8.shape[:2] != (h, w):
            mask_u8 = cv2.resize(mask_u8, (w, h), interpolation=cv2.INTER_NEAREST)

        # Light morphological closing to bridge small internal gaps (e.g., car windows vs body)
        ksize = max(3, int(min(h, w) * 0.008) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            raise ValueError("分割结果为空，请换一个位置或拖拽粗框重试。")

        # Prefer contour containing the last positive click; fallback to largest area
        chosen = None
        if has_pts and labels is not None:
            pos_pts = [pt for pt, lb in zip(pts_px, labels) if int(lb) == 1]
            if pos_pts:
                last_pos = pos_pts[-1]
                for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
                    if cv2.pointPolygonTest(cnt, (last_pos[0], last_pos[1]), False) >= 0:
                        chosen = cnt
                        break
        if chosen is None:
            chosen = max(contours, key=cv2.contourArea)

        if cv2.contourArea(chosen) < 12:
            raise ValueError("分割出的目标区域过小，请放大图片后重试。")

        # Simplify contour cleanly into 8-16 editable vertices (easy to grab & drag)
        peri = cv2.arcLength(chosen, True)
        approx = chosen
        for eps_ratio in (0.010, 0.015, 0.022, 0.030, 0.042, 0.055):
            cand = cv2.approxPolyDP(chosen, eps_ratio * peri, True)
            if len(cand) >= 4:
                approx = cand
            if len(cand) <= target_max_vertices:
                break

        poly_pts = approx.reshape(-1, 2)
        polygon_norm = [
            [round(float(x) / w, 5), round(float(y) / h, 5)]
            for x, y in poly_pts
        ]

        x, y, bw, bh = cv2.boundingRect(chosen)
        out_bbox_norm = [
            round(float(x) / w, 5),
            round(float(y) / h, 5),
            round(float(x + bw) / w, 5),
            round(float(y + bh) / h, 5),
        ]

        return {
            "polygon": polygon_norm,
            "bbox": out_bbox_norm,
            "vertex_count": len(polygon_norm),
        }
