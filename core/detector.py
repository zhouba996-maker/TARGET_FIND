from __future__ import annotations

import logging
import threading
from typing import Optional

import numpy as np
import torch

from .types import BBox

logger = logging.getLogger(__name__)


class YOLOEVisualPromptDetector:
    """Thread-safe shared YOLOE visual-prompt detector supporting concurrent multi-target & multi-stream tasks.

    A single GPU model instance is shared across all live stream tasks. Before inference,
    the active task binds its multi-target VPE signature (cached to avoid redundant head updates
    when consecutive frames come from the same task).
    """

    def __init__(
        self,
        weights_path: str = "yoloe-11s-seg.pt",
        device: str = "cuda:0",
        use_fp16: bool = True,
        imgsz: int = 640,
        conf: float = 0.12,
        iou: float = 0.50,
        max_det: int = 16,
    ):
        from ultralytics import YOLOE

        self.weights_path = weights_path
        self.device = device if torch.cuda.is_available() else "cpu"
        self.use_fp16 = use_fp16 and self.device.startswith("cuda")
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.max_det = max_det

        self._gpu_lock = threading.Lock()
        self._active_signature: str = ""
        self._slot_to_target: list[str] = []

        logger.info("Loading YOLOE model %s on %s (fp16=%s)...", weights_path, self.device, self.use_fp16)
        self.model = YOLOE(weights_path)
        self.model.to(self.device)
        logger.info("YOLOE model loaded.")

    def encode_reference(
        self,
        ref_img_bgr: np.ndarray,
        bbox: BBox,
        fg_mask: Optional[np.ndarray] = None,
    ) -> torch.Tensor:
        """Extract visual prompt embedding (VPE) of shape (1, 1, 512) from reference image + mask/box."""
        from ultralytics.data.augment import LoadVisualPrompt
        from ultralytics.engine.predictor import BasePredictor
        from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

        h, w = ref_img_bgr.shape[:2]
        use_mask = fg_mask is not None and fg_mask.shape[:2] == (h, w) and int((fg_mask > 0).sum()) >= 16

        with self._gpu_lock:
            predictor = YOLOEVPSegPredictor(
                overrides={
                    "imgsz": self.imgsz,
                    "device": self.device,
                    "verbose": False,
                    "model": self.weights_path,
                },
                _callbacks=self.model.callbacks,
            )
            predictor.setup_model(self.model.model, verbose=False)

            if use_mask:
                predictor.setup_source(ref_img_bgr)
                _, im0s, _ = next(iter(predictor.dataset))
                im = BasePredictor.preprocess(predictor, im0s)
                dst_shape = tuple(im.shape[2:])
                mask_u8 = ((fg_mask > 0).astype(np.uint8)) * 255
                resized = predictor.pre_transform([mask_u8])[0]
                if resized.ndim == 3:
                    resized = resized[..., 0]
                resized = resized.copy()
                resized[resized == 114] = 0
                mask_bin = (resized > 127).astype(np.float32)[None, :, :]

                cls_arr = np.array([0], dtype=np.int32)
                visuals = LoadVisualPrompt().get_visuals(cls_arr, dst_shape, bboxes=None, masks=mask_bin)
                visuals = visuals.unsqueeze(0).to(predictor.device)
                if predictor.model.fp16:
                    visuals = visuals.half()
                with torch.inference_mode():
                    vpe = predictor.model(im, vpe=visuals, return_vpe=True).detach().clone()
                self._active_signature = ""
                return vpe

            x1, y1, x2, y2 = bbox.as_int_xyxy(w, h)
            prompts = {
                "bboxes": np.array([[x1, y1, x2, y2]], dtype=np.float32),
                "cls": np.array([0], dtype=np.int32),
            }
            predictor.set_prompts(prompts)
            vpe = predictor.get_vpe(ref_img_bgr).detach().clone()
            self._active_signature = ""
            return vpe

    def encode_text_prompt(self, prompts: list[str]) -> torch.Tensor:
        """Encode open-vocabulary English text prompt(s) into a (1, M, 512) tensor via MobileCLIP."""
        clean = [p.strip() for p in prompts if p.strip()]
        if not clean:
            raise ValueError("文本提示词不能为空。")
        with self._gpu_lock:
            tpe = self.model.get_text_pe(clean).detach().clone().to(self.device)
            self._active_signature = ""
            return tpe

    def _bind_groups_locked(
        self,
        signature: str,
        target_vpe_groups: list[tuple[str, torch.Tensor]],
    ) -> None:
        if self._active_signature == signature and self._slot_to_target:
            return
        slot_to_target: list[str] = []
        vpe_parts: list[torch.Tensor] = []
        for target_id, vpe in target_vpe_groups:
            n_slots = int(vpe.shape[1]) if vpe.ndim == 3 else 1
            vpe_parts.append(vpe)
            slot_to_target.extend([target_id] * n_slots)

        stacked = torch.cat(vpe_parts, dim=1)  # (1, total_slots, 512)
        names = [f"slot_{i}" for i in range(len(slot_to_target))]
        self.model.set_classes(names, stacked)
        self.model.predictor = None
        self._slot_to_target = slot_to_target
        self._active_signature = signature

    def detect_multi_target(
        self,
        frame_bgr: np.ndarray,
        signature: str,
        target_vpe_groups: list[tuple[str, torch.Tensor]],
        conf: Optional[float] = None,
        iou: Optional[float] = None,
        max_det_per_target: Optional[int] = None,
    ) -> dict[str, list[tuple[BBox, float]]]:
        """Run single forward pass to detect candidates for all active targets simultaneously."""
        if not target_vpe_groups:
            return {}

        limit = max_det_per_target if max_det_per_target is not None else self.max_det
        nms_iou = min(0.40, iou if iou is not None else self.iou)

        with self._gpu_lock:
            self._bind_groups_locked(signature, target_vpe_groups)
            results = self.model.predict(
                frame_bgr,
                imgsz=self.imgsz,
                conf=conf if conf is not None else self.conf,
                iou=iou if iou is not None else self.iou,
                max_det=limit * max(2, len(target_vpe_groups) * 2),
                device=self.device,
                half=self.use_fp16,
                verbose=False,
            )
            slot_map = list(self._slot_to_target)

        grouped: dict[str, list[tuple[BBox, float]]] = {tid: [] for tid, _ in target_vpe_groups}
        if not results:
            return grouped
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return grouped

        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        clss = boxes.cls.detach().cpu().numpy().astype(int)

        for box_arr, score, cls_idx in zip(xyxy, confs, clss):
            if 0 <= cls_idx < len(slot_map):
                tid = slot_map[cls_idx]
                x1, y1, x2, y2 = float(box_arr[0]), float(box_arr[1]), float(box_arr[2]), float(box_arr[3])
                if (x2 - x1) >= 6.0 and (y2 - y1) >= 6.0:
                    grouped[tid].append((BBox(x1, y1, x2, y2), float(score)))

        for tid in grouped:
            grouped[tid] = self._nms(grouped[tid], iou_thresh=nms_iou, contain_thresh=0.72)[:limit]
        return grouped

    def detect_multi_target_tiled(
        self,
        frame_bgr: np.ndarray,
        signature: str,
        target_vpe_groups: list[tuple[str, torch.Tensor]],
        overlap: float = 0.15,
        conf: Optional[float] = None,
    ) -> dict[str, list[tuple[BBox, float]]]:
        """2x2 SAHI-style tiled inference for recovering tiny drone targets across all active slots."""
        if not target_vpe_groups:
            return {}

        h, w = frame_bgr.shape[:2]
        half_w = int(w * (0.5 + overlap * 0.5))
        half_h = int(h * (0.5 + overlap * 0.5))
        offsets = [
            (0, 0, half_w, half_h),
            (w - half_w, 0, w, half_h),
            (0, h - half_h, half_w, h),
            (w - half_w, h - half_h, w, h),
        ]

        merged: dict[str, list[tuple[BBox, float]]] = {tid: [] for tid, _ in target_vpe_groups}
        for ox1, oy1, ox2, oy2 in offsets:
            tile = frame_bgr[oy1:oy2, ox1:ox2]
            tile_res = self.detect_multi_target(
                tile, signature, target_vpe_groups, conf=conf, max_det_per_target=8
            )
            for tid, dets in tile_res.items():
                for b, s in dets:
                    merged[tid].append((BBox(b.x1 + ox1, b.y1 + oy1, b.x2 + ox1, b.y2 + oy1), s))

        for tid in merged:
            merged[tid] = self._nms(merged[tid], iou_thresh=0.40, contain_thresh=0.72)[: self.max_det]
        return merged

    @staticmethod
    def _nms(
        items: list[tuple[BBox, float]],
        iou_thresh: float = 0.40,
        contain_thresh: float = 0.72,
    ) -> list[tuple[BBox, float]]:
        """Suppress overlapping and nested (part-inside-whole) duplicate boxes."""
        if len(items) <= 1:
            return items
        items = sorted(items, key=lambda x: x[1], reverse=True)
        kept: list[tuple[BBox, float]] = []
        for box, score in items:
            keep = True
            for kbox, _ in kept:
                xx1 = max(box.x1, kbox.x1)
                yy1 = max(box.y1, kbox.y1)
                xx2 = min(box.x2, kbox.x2)
                yy2 = min(box.y2, kbox.y2)
                inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
                union = box.area + kbox.area - inter + 1e-6
                min_area = min(box.area, kbox.area) + 1e-6
                if (inter / union) > iou_thresh or (inter / min_area) >= contain_thresh:
                    keep = False
                    break
            if keep:
                kept.append((box, score))
        return kept
