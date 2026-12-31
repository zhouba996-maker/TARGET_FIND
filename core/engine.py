from __future__ import annotations

import base64
import logging
import threading
import time
import uuid
from typing import Optional

import cv2
import numpy as np
import torch

from config import AppConfig
from .detector import YOLOEVisualPromptDetector
from .feature_extractor import VisualFeatureExtractor
from .segmenter import ClickTargetSegmenter
from .tracker import DroneGMCTracker, SparseOpticalFlowGMC
from .types import (
    BBox,
    DebugCandidate,
    Detection,
    ReferenceView,
    TARGET_PALETTE_BGR,
    TargetSlot,
    TrackedObject,
    bgr_to_hex,
)

logger = logging.getLogger(__name__)
MAX_REFERENCE_VIEWS = 6
MAX_CONCURRENT_TARGETS = 6


class SharedVisionModels:
    """Singleton GPU model registry shared across all concurrent stream tasks.

    Ensures VRAM stays constant (~3GB) even when running multiple RTMP streams simultaneously.
    """

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.detector = YOLOEVisualPromptDetector(
            weights_path=cfg.yoloe_weights,
            device=cfg.device,
            use_fp16=cfg.use_fp16,
            imgsz=cfg.yoloe_imgsz,
            conf=cfg.yoloe_conf,
            iou=cfg.yoloe_iou,
            max_det=cfg.max_proposals,
        )
        self.extractor = VisualFeatureExtractor(
            model_name=cfg.dinov2_model_name,
            img_size=cfg.dinov2_img_size,
            device=cfg.device,
            use_fp16=cfg.use_fp16,
        )
        self.segmenter = ClickTargetSegmenter(cfg.sam_weights, device=cfg.device)
        self._extractor_lock = threading.Lock()

    def build_prototypes(self, crop: np.ndarray, crop_mask: Optional[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        with self._extractor_lock:
            return self.extractor.build_reference_prototypes(crop, crop_mask)

    def extract_batch_features(
        self,
        frame_bgr: np.ndarray,
        boxes: list[BBox],
        need_color: bool = True,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        with self._extractor_lock:
            return self.extractor.extract_batch_features(frame_bgr, boxes, need_color=need_color)

    def score_candidates(
        self,
        frame_bgr: np.ndarray,
        boxes: list[BBox],
        ref_prototypes: np.ndarray,
        ref_color_hists: Optional[np.ndarray],
        color_weight: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        with self._extractor_lock:
            return self.extractor.score_candidates(
                frame_bgr=frame_bgr,
                boxes=boxes,
                ref_prototypes=ref_prototypes,
                ref_color_hists=ref_color_hists,
                color_weight=color_weight,
            )


class VisualTargetEngine:
    """Per-stream multi-target visual matching & drone GMC tracking engine.

    Supports tracking up to 6 concurrent independent TargetSlots (each with 1..6 views),
    each rendered in a distinct color with its own isolated GMC tracker.
    """

    def __init__(self, cfg: AppConfig, models: Optional[SharedVisionModels] = None):
        self.cfg = cfg
        self.models = models if models is not None else SharedVisionModels(cfg)
        self._lock = threading.RLock()

        # Ordered dict of concurrent target slots: target_id -> TargetSlot
        self._targets: dict[str, TargetSlot] = {}
        # Independent tracker per target_id, sharing one global optical-flow GMC per frame
        self._trackers: dict[str, DroneGMCTracker] = {}
        self._shared_gmc = SparseOpticalFlowGMC()
        self._color_cursor: int = 0
        self._signature_version: int = 0

        self._frame_idx: int = 0
        self._frames_without_target: int = 0

        # Runtime tunable parameters
        self.detect_interval: int = cfg.detect_interval
        self.yoloe_conf: float = cfg.yoloe_conf
        self.sim_high_thresh: float = cfg.sim_high_thresh
        self.sim_low_thresh: float = cfg.sim_low_thresh
        self.color_weight: float = cfg.color_weight
        self.enable_sahi_fallback: bool = cfg.enable_sahi_fallback
        self.debug_overlay: bool = False

    def _new_tracker(self) -> DroneGMCTracker:
        return DroneGMCTracker(
            enable_gmc=self.cfg.enable_gmc,
            min_hits=self.cfg.track_min_hits,
            max_age=self.cfg.track_max_age,
            iou_thresh=self.cfg.track_iou_thresh,
            high_score_thresh=self.sim_high_thresh,
            low_score_thresh=self.sim_low_thresh,
        )

    def _next_color(self) -> tuple[int, int, int]:
        color = TARGET_PALETTE_BGR[self._color_cursor % len(TARGET_PALETTE_BGR)]
        self._color_cursor += 1
        return color

    def _rebuild_slot_locked(self, slot: TargetSlot) -> None:
        pe_parts = []
        if slot.views:
            pe_parts.extend(v.yoloe_vpe for v in slot.views if v.yoloe_vpe is not None)
            slot.dino_prototypes = np.concatenate([v.dino_prototypes for v in slot.views], axis=0)
            slot.color_hists = np.stack([v.color_hist for v in slot.views], axis=0)
            slot.ref_crop_bgr = slot.views[-1].ref_crop_bgr
        else:
            slot.dino_prototypes = None
            slot.color_hists = None
            slot.ref_crop_bgr = None

        if slot.text_pe is not None:
            pe_parts.append(slot.text_pe)

        slot.yoloe_vpe = torch.cat(pe_parts, dim=1) if pe_parts else None
        self._signature_version += 1

    @property
    def active_targets(self) -> list[TargetSlot]:
        with self._lock:
            return [t for t in self._targets.values() if t.enabled and t.has_prompt]

    def get_params(self) -> dict:
        with self._lock:
            return {
                "sim_high_thresh": self.sim_high_thresh,
                "sim_low_thresh": self.sim_low_thresh,
                "yoloe_conf": self.yoloe_conf,
                "detect_interval": self.detect_interval,
                "color_weight": self.color_weight,
                "enable_sahi_fallback": self.enable_sahi_fallback,
                "debug_overlay": self.debug_overlay,
            }

    def update_params(
        self,
        sim_high_thresh: Optional[float] = None,
        sim_low_thresh: Optional[float] = None,
        yoloe_conf: Optional[float] = None,
        detect_interval: Optional[int] = None,
        color_weight: Optional[float] = None,
        enable_sahi_fallback: Optional[bool] = None,
        debug_overlay: Optional[bool] = None,
    ) -> None:
        with self._lock:
            if sim_high_thresh is not None:
                self.sim_high_thresh = float(sim_high_thresh)
            if sim_low_thresh is not None:
                self.sim_low_thresh = float(sim_low_thresh)
            if yoloe_conf is not None:
                self.yoloe_conf = float(yoloe_conf)
            if detect_interval is not None:
                self.detect_interval = max(1, int(detect_interval))
            if color_weight is not None:
                self.color_weight = float(np.clip(color_weight, 0.0, 0.6))
            if enable_sahi_fallback is not None:
                self.enable_sahi_fallback = bool(enable_sahi_fallback)
            if debug_overlay is not None:
                self.debug_overlay = bool(debug_overlay)
            for trk in self._trackers.values():
                trk.update_thresholds(self.sim_high_thresh, self.sim_low_thresh)

    def create_empty_target(self, name: str) -> TargetSlot:
        """Create a named target slot ready for adding feature views."""
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("请输入目标名称。")
        with self._lock:
            if len(self._targets) >= MAX_CONCURRENT_TARGETS:
                raise ValueError(f"最多同时追踪 {MAX_CONCURRENT_TARGETS} 个不同目标。")
            new_id = uuid.uuid4().hex[:8]
            slot = TargetSlot(
                target_id=new_id,
                name=clean_name,
                color_bgr=self._next_color(),
                views=[],
            )
            self._targets[new_id] = slot
            self._trackers[new_id] = self._new_tracker()
            logger.info("Created empty target slot [%s:'%s']", new_id, clean_name)
            return slot

    def add_or_append_target(
        self,
        ref_img_bgr: np.ndarray,
        bbox: BBox,
        name: str = "目标",
        fg_mask: Optional[np.ndarray] = None,
        target_id: Optional[str] = None,
        replace_all: bool = False,
    ) -> TargetSlot:
        """Create a new TargetSlot or append a new angle view to an existing TargetSlot."""
        h, w = ref_img_bgr.shape[:2]
        x1, y1, x2, y2 = bbox.as_int_xyxy(w, h)
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            raise ValueError("所选目标区域过小（至少 8x8 像素）。")

        with self._lock:
            if not replace_all:
                if target_id and target_id in self._targets:
                    if len(self._targets[target_id].views) >= MAX_REFERENCE_VIEWS:
                        raise ValueError(f"单个目标最多支持 {MAX_REFERENCE_VIEWS} 个视角。")
                elif len(self._targets) >= MAX_CONCURRENT_TARGETS:
                    raise ValueError(f"最多同时追踪 {MAX_CONCURRENT_TARGETS} 个不同目标。")

        crop = ref_img_bgr[y1:y2, x1:x2].copy()
        crop_mask = None
        display_crop = crop
        if fg_mask is not None and fg_mask.shape[:2] == (h, w) and int((fg_mask > 0).sum()) >= 16:
            crop_mask = fg_mask[y1:y2, x1:x2].copy()
            display_crop = crop.copy()
            bg = crop_mask == 0
            display_crop[bg] = (display_crop[bg].astype(np.float32) * 0.35).astype(np.uint8)
            contours, _ = cv2.findContours(
                ((crop_mask > 0).astype(np.uint8)) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(display_crop, contours, -1, (0, 230, 80), 2)

        t0 = time.perf_counter()
        dino_prototypes, color_hist = self.models.build_prototypes(crop, crop_mask)
        vpe = self.models.detector.encode_reference(ref_img_bgr, BBox(x1, y1, x2, y2), fg_mask=fg_mask)

        view = ReferenceView(
            view_id=uuid.uuid4().hex[:8],
            mode="mask" if crop_mask is not None else "bbox",
            ref_crop_bgr=display_crop,
            ref_bbox=BBox(x1, y1, x2, y2),
            dino_prototypes=dino_prototypes,
            color_hist=color_hist,
            yoloe_vpe=vpe,
        )

        with self._lock:
            if replace_all:
                self._targets.clear()
                self._trackers.clear()
                self._color_cursor = 0

            if target_id and target_id in self._targets and not replace_all:
                slot = self._targets[target_id]
                slot.views.append(view)
                if name.strip():
                    slot.name = name.strip()
                self._rebuild_slot_locked(slot)
            else:
                new_id = uuid.uuid4().hex[:8]
                clean_name = name.strip() or f"目标 {len(self._targets) + 1}"
                slot = TargetSlot(
                    target_id=new_id,
                    name=clean_name,
                    color_bgr=self._next_color(),
                    views=[view],
                )
                self._rebuild_slot_locked(slot)
                self._targets[new_id] = slot
                self._trackers[new_id] = self._new_tracker()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        logger.info(
            "Target [%s:'%s'] updated (views=%d, total_targets=%d) in %.1fms",
            slot.target_id,
            slot.name,
            slot.view_count,
            len(self._targets),
            elapsed_ms,
        )
        return slot

    def set_target_text_prompt(self, target_id: str, text_prompt: str) -> TargetSlot:
        """Bind or clear open-vocabulary English text prompt(s) on a target slot."""
        with self._lock:
            slot = self._targets.get(target_id)
            if slot is None:
                raise ValueError(f"目标不存在: {target_id}")

        clean_str = text_prompt.strip()
        if not clean_str:
            tpe = None
        else:
            parts = [p.strip() for p in clean_str.replace("，", ",").split(",") if p.strip()]
            tpe = self.models.detector.encode_text_prompt(parts)

        with self._lock:
            slot = self._targets.get(target_id)
            if slot is None:
                raise ValueError(f"目标不存在: {target_id}")
            slot.text_prompt = clean_str
            slot.text_pe = tpe
            self._rebuild_slot_locked(slot)
            if not slot.has_prompt and target_id in self._trackers:
                self._trackers[target_id].reset()
            logger.info("Updated text prompt on [%s:'%s'] -> '%s' (mode=%s)", slot.target_id, slot.name, clean_str, slot.prompt_mode)
            return slot

    def load_profile_as_target(
        self,
        name: str,
        views: list[ReferenceView],
        params: Optional[dict] = None,
        replace_all: bool = False,
        profile_id: Optional[str] = None,
        text_prompt: str = "",
        text_pe: Optional[object] = None,
    ) -> TargetSlot:
        """Load a saved profile into a new concurrent TargetSlot (or replace all)."""
        with self._lock:
            if replace_all:
                self._targets.clear()
                self._trackers.clear()
                self._color_cursor = 0
            elif len(self._targets) >= MAX_CONCURRENT_TARGETS:
                raise ValueError(f"最多同时追踪 {MAX_CONCURRENT_TARGETS} 个不同目标。")

            new_id = uuid.uuid4().hex[:8]
            slot = TargetSlot(
                target_id=new_id,
                name=name.strip() or f"目标 {len(self._targets) + 1}",
                color_bgr=self._next_color(),
                source_profile_id=profile_id,
                text_prompt=text_prompt,
                text_pe=text_pe,
                views=list(views)[:MAX_REFERENCE_VIEWS],
            )
            self._rebuild_slot_locked(slot)
            self._targets[new_id] = slot
            self._trackers[new_id] = self._new_tracker()

            if params and replace_all:
                self.update_params(
                    sim_high_thresh=params.get("sim_high_thresh"),
                    sim_low_thresh=params.get("sim_low_thresh"),
                    yoloe_conf=params.get("yoloe_conf"),
                    detect_interval=params.get("detect_interval"),
                    color_weight=params.get("color_weight"),
                    enable_sahi_fallback=params.get("enable_sahi_fallback"),
                )
            return slot

    def bind_target_to_profile(self, target_id: str, profile_id: str, new_name: Optional[str] = None) -> bool:
        """Mark a custom target slot as persisted in the profile library."""
        with self._lock:
            slot = self._targets.get(target_id)
            if slot is None:
                return False
            slot.source_profile_id = profile_id
            if new_name and new_name.strip():
                slot.name = new_name.strip()
            return True

    def toggle_target(self, target_id: str, enabled: bool) -> bool:
        with self._lock:
            if target_id not in self._targets:
                return False
            self._targets[target_id].enabled = enabled
            if not enabled and target_id in self._trackers:
                self._trackers[target_id].reset()
            self._signature_version += 1
            return True

    def remove_target(self, target_id: str) -> bool:
        with self._lock:
            if target_id not in self._targets:
                return False
            del self._targets[target_id]
            self._trackers.pop(target_id, None)
            self._signature_version += 1
            return True

    def remove_target_view(self, target_id: str, view_id: str) -> bool:
        with self._lock:
            slot = self._targets.get(target_id)
            if slot is None:
                return False
            slot.views = [v for v in slot.views if v.view_id != view_id]
            self._rebuild_slot_locked(slot)
            if not slot.has_prompt and target_id in self._trackers:
                self._trackers[target_id].reset()
            return True

    def export_target_data(self, target_id: Optional[str] = None) -> tuple[str, list[ReferenceView], str, Optional[object]]:
        with self._lock:
            slot = self._targets.get(target_id) if target_id else (next(iter(self._targets.values())) if self._targets else None)
            if slot is None:
                return "", [], "", None
            return slot.name, list(slot.views), slot.text_prompt, slot.text_pe

    def export_target_views(self, target_id: Optional[str] = None) -> tuple[str, list[ReferenceView]]:
        name, views, _, _ = self.export_target_data(target_id)
        return name, views

    def clear_all_targets(self) -> None:
        with self._lock:
            self._targets.clear()
            self._trackers.clear()
            self._color_cursor = 0
            self._signature_version += 1

    def get_targets_summary(self) -> list[dict]:
        with self._lock:
            result = []
            for slot in self._targets.values():
                views_out = []
                for idx, v in enumerate(slot.views):
                    thumb_b64 = ""
                    if v.ref_crop_bgr is not None and v.ref_crop_bgr.size > 0:
                        ch, cw = v.ref_crop_bgr.shape[:2]
                        scale = min(96.0 / max(ch, cw), 1.0)
                        small = cv2.resize(
                            v.ref_crop_bgr,
                            (max(16, int(cw * scale)), max(16, int(ch * scale))),
                            interpolation=cv2.INTER_AREA,
                        )
                        ok, buf = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                        if ok:
                            thumb_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
                    views_out.append(
                        {
                            "index": idx + 1,
                            "view_id": v.view_id,
                            "mode": v.mode,
                            "thumb": thumb_b64,
                        }
                    )
                result.append(
                    {
                        "target_id": slot.target_id,
                        "name": slot.name,
                        "color_hex": bgr_to_hex(slot.color_bgr),
                        "enabled": slot.enabled,
                        "source_profile_id": slot.source_profile_id,
                        "is_from_profile": slot.source_profile_id is not None,
                        "text_prompt": slot.text_prompt,
                        "prompt_mode": slot.prompt_mode,
                        "view_count": slot.view_count,
                        "views": views_out,
                    }
                )
            return result

    def process_frame(
        self,
        frame_bgr: np.ndarray,
    ) -> tuple[list[TrackedObject], list[DebugCandidate], float, float]:
        """Process one live frame across all active concurrent TargetSlots.

        Returns:
            tracks: all confirmed/coasting TrackedObjects across all targets
            debug_candidates: diagnostic candidate info (populated when debug_overlay=True)
            infer_ms: AI detection + DINOv2 time in ms
            gmc_ms: GMC + tracker update time in ms
        """
        with self._lock:
            active = [t for t in self._targets.values() if t.enabled and t.has_prompt]
            if not active:
                return [], [], 0.0, 0.0

            self._frame_idx += 1
            should_detect = (self._frame_idx % self.detect_interval == 1) or (self.detect_interval == 1)
            signature = f"{id(self)}:{self._signature_version}"
            vpe_groups = [(t.target_id, t.yoloe_vpe) for t in active]
            slot_map = {t.target_id: t for t in active}

            all_tracks: list[TrackedObject] = []
            debug_cands: list[DebugCandidate] = []
            infer_ms = 0.0

            if should_detect:
                t_ai = time.perf_counter()
                use_sahi = (
                    self.enable_sahi_fallback
                    and self._frames_without_target >= self.cfg.sahi_interval_frames
                    and (self._frames_without_target % self.cfg.sahi_interval_frames == 0)
                )
                if use_sahi:
                    grouped_raw = self.models.detector.detect_multi_target_tiled(
                        frame_bgr, signature, vpe_groups, conf=self.yoloe_conf
                    )
                else:
                    grouped_raw = self.models.detector.detect_multi_target(
                        frame_bgr, signature, vpe_groups, conf=self.yoloe_conf
                    )

                grouped_dets: dict[str, list[Detection]] = {t.target_id: [] for t in active}

                # Split into: (a) text-only slots (fast path: skip DINOv2) vs (b) visual/hybrid slots (merged DINOv2 batch)
                all_boxes: list[BBox] = []
                slices: list[tuple[str, int, int, list[float]]] = []
                for tid, raw_list in grouped_raw.items():
                    if not raw_list:
                        continue
                    slot = slot_map[tid]
                    if slot.dino_prototypes is None:
                        # Text-only fast path: zero DINOv2 overhead
                        for box, dconf in raw_list:
                            mapped_score = float(min(1.0, 0.35 + dconf * 0.85))
                            det = Detection(
                                bbox=box,
                                det_conf=float(dconf),
                                visual_sim=float(dconf),
                                color_sim=0.0,
                                combined_score=mapped_score,
                                embedding=None,
                                target_id=slot.target_id,
                                target_name=slot.name,
                                color_bgr=slot.color_bgr,
                            )
                            grouped_dets[tid].append(det)
                            if self.debug_overlay:
                                debug_cands.append(
                                    DebugCandidate(
                                        bbox=box,
                                        target_id=slot.target_id,
                                        target_name=slot.name,
                                        color_bgr=slot.color_bgr,
                                        det_conf=det.det_conf,
                                        visual_sim=det.visual_sim,
                                        color_sim=0.0,
                                        combined_score=mapped_score,
                                        passed=(mapped_score >= self.sim_low_thresh),
                                    )
                                )
                    else:
                        start = len(all_boxes)
                        all_boxes.extend(b for b, _ in raw_list)
                        slices.append((tid, start, len(all_boxes), [c for _, c in raw_list]))

                if all_boxes:
                    all_embs, all_hists = self.models.extract_batch_features(
                        frame_bgr, all_boxes, need_color=(self.color_weight > 0.0)
                    )
                    for tid, start, end, det_confs in slices:
                        slot = slot_map[tid]
                        sub_embs = all_embs[start:end]
                        sub_hists = all_hists[start:end] if all_hists is not None else None
                        vis_sims, col_sims, combined = self.models.extractor.score_from_features(
                            sub_embs, sub_hists, slot.dino_prototypes, slot.color_hists, self.color_weight
                        )
                        for i in range(end - start):
                            box = all_boxes[start + i]
                            final_score = float(0.85 * combined[i] + 0.15 * min(1.0, det_confs[i] * 1.5))
                            det = Detection(
                                bbox=box,
                                det_conf=float(det_confs[i]),
                                visual_sim=float(vis_sims[i]),
                                color_sim=float(col_sims[i]),
                                combined_score=final_score,
                                embedding=sub_embs[i],
                                target_id=slot.target_id,
                                target_name=slot.name,
                                color_bgr=slot.color_bgr,
                            )
                            grouped_dets[tid].append(det)
                            if self.debug_overlay:
                                debug_cands.append(
                                    DebugCandidate(
                                        bbox=box,
                                        target_id=slot.target_id,
                                        target_name=slot.name,
                                        color_bgr=slot.color_bgr,
                                        det_conf=det.det_conf,
                                        visual_sim=det.visual_sim,
                                        color_sim=det.color_sim,
                                        combined_score=final_score,
                                        passed=(final_score >= self.sim_low_thresh),
                                    )
                                )
                infer_ms = (time.perf_counter() - t_ai) * 1000.0

                t_trk = time.perf_counter()
                # Compute global camera optical-flow warp ONCE per frame and reuse across all targets
                shared_warp = self._shared_gmc.compute(frame_bgr) if self.cfg.enable_gmc else None
                for slot in active:
                    trk = self._trackers.setdefault(slot.target_id, self._new_tracker())
                    all_tracks.extend(
                        trk.update(frame_bgr, grouped_dets.get(slot.target_id, []), precomputed_warp=shared_warp)
                    )
                gmc_ms = (time.perf_counter() - t_trk) * 1000.0
            else:
                t_trk = time.perf_counter()
                shared_warp = self._shared_gmc.compute(frame_bgr) if self.cfg.enable_gmc else None
                for slot in active:
                    trk = self._trackers.setdefault(slot.target_id, self._new_tracker())
                    all_tracks.extend(trk.predict_only(frame_bgr, precomputed_warp=shared_warp))
                gmc_ms = (time.perf_counter() - t_trk) * 1000.0

            if all_tracks:
                self._frames_without_target = 0
            else:
                self._frames_without_target += 1

            return all_tracks, debug_cands, infer_ms, gmc_ms
