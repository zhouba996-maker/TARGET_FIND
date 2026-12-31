from __future__ import annotations

import logging
from typing import Optional

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

from .types import BBox

logger = logging.getLogger(__name__)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class VisualFeatureExtractor:
    """Self-supervised DINOv2 appearance encoder + HSV color descriptor.

    Runs batch inference in FP16 on CUDA for fast visual similarity verification
    without relying on any predefined class labels or text prompts.
    """

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        img_size: int = 224,
        device: str = "cuda:0",
        use_fp16: bool = True,
    ):
        self.model_name = model_name
        self.img_size = img_size
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.use_fp16 = use_fp16 and self.device.type == "cuda"

        logger.info("Loading DINOv2 model %s on %s (fp16=%s)...", model_name, self.device, self.use_fp16)
        self.model = timm.create_model(
            model_name,
            pretrained=True,
            img_size=img_size,
            num_classes=0,
        )
        self.model.eval().to(self.device)
        if self.use_fp16:
            self.model.half()

        # Warmup once to trigger cuDNN/kernel init
        with torch.inference_mode():
            dummy = torch.zeros((1, 3, img_size, img_size), device=self.device)
            if self.use_fp16:
                dummy = dummy.half()
            _ = self.model(dummy)
        logger.info("DINOv2 model ready.")

    def _preprocess_batch(self, crops_bgr: list[np.ndarray]) -> torch.Tensor:
        tensors = []
        for crop in crops_bgr:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            arr = resized.astype(np.float32) / 255.0
            arr = np.transpose(arr, (2, 0, 1))  # CHW
            tensors.append(arr)
        batch = np.stack(tensors, axis=0)
        batch = (batch - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(batch).to(self.device, non_blocking=True)
        if self.use_fp16:
            tensor = tensor.half()
        return tensor

    @staticmethod
    def extract_color_hist(
        crop_bgr: np.ndarray,
        crop_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute L2-normalized HSV color histogram (downscaled to <=64px for 5-10x faster CPU speed).

        When an exact foreground mask is supplied, only pixels inside the user-drawn
        contour are counted, completely eliminating background color contamination.
        """
        h, w = crop_bgr.shape[:2]
        has_mask = (
            crop_mask is not None
            and crop_mask.shape[:2] == (h, w)
            and int((crop_mask > 0).sum()) >= 8
        )

        if has_mask:
            work_bgr = crop_bgr
            work_mask = ((crop_mask > 0).astype(np.uint8)) * 255
            if h > 64 or w > 64:
                work_bgr = cv2.resize(work_bgr, (64, 64), interpolation=cv2.INTER_AREA)
                work_mask = cv2.resize(work_mask, (64, 64), interpolation=cv2.INTER_NEAREST)
            hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], work_mask, [12, 6, 4], [0, 180, 0, 256, 0, 256]).flatten()
        else:
            y1, y2 = int(h * 0.1), max(int(h * 0.9), int(h * 0.1) + 1)
            x1, x2 = int(w * 0.1), max(int(w * 0.9), int(w * 0.1) + 1)
            center = crop_bgr[y1:y2, x1:x2]
            if center.size == 0:
                center = crop_bgr
            ch, cw = center.shape[:2]
            if ch > 64 or cw > 64:
                center = cv2.resize(center, (64, 64), interpolation=cv2.INTER_AREA)
            hsv = cv2.cvtColor(center, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 4], [0, 180, 0, 256, 0, 256]).flatten()
        hist = hist.astype(np.float32)
        norm = np.linalg.norm(hist) + 1e-8
        return hist / norm

    @staticmethod
    def _apply_neutral_mask(crop_bgr: np.ndarray, crop_mask: np.ndarray) -> np.ndarray:
        """Replace background pixels outside the user contour with ImageNet neutral gray."""
        masked = crop_bgr.copy()
        bg = crop_mask == 0
        # ImageNet mean in BGR order: (104, 116, 124)
        masked[bg] = (104, 116, 124)
        return masked

    def build_reference_prototypes(
        self,
        ref_crop_bgr: np.ndarray,
        ref_crop_mask: Optional[np.ndarray] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build multi-view prototype bank from the user-selected reference target.

        If an exact contour mask is provided, background pixels are masked out to neutral
        gray for DINOv2 prototypes and excluded completely from the HSV color histogram.
        """
        has_mask = (
            ref_crop_mask is not None
            and ref_crop_mask.shape[:2] == ref_crop_bgr.shape[:2]
            and int((ref_crop_mask > 0).sum()) >= 16
        )

        if has_mask:
            primary = self._apply_neutral_mask(ref_crop_bgr, ref_crop_mask)
            aug_crops: list[np.ndarray] = [
                primary,
                cv2.flip(primary, 1),
                np.clip(primary.astype(np.float32) * 1.15, 0, 255).astype(np.uint8),
                np.clip(primary.astype(np.float32) * 0.85, 0, 255).astype(np.uint8),
                # Keep one softly blended context view so tight-box live crops still match well
                cv2.addWeighted(ref_crop_bgr, 0.35, primary, 0.65, 0),
            ]
            color_hist = self.extract_color_hist(ref_crop_bgr, ref_crop_mask)
        else:
            aug_crops = [
                ref_crop_bgr,
                cv2.flip(ref_crop_bgr, 1),
                np.clip(ref_crop_bgr.astype(np.float32) * 1.15, 0, 255).astype(np.uint8),
                np.clip(ref_crop_bgr.astype(np.float32) * 0.85, 0, 255).astype(np.uint8),
            ]
            h, w = ref_crop_bgr.shape[:2]
            if h >= 20 and w >= 20:
                dy, dx = int(h * 0.08), int(w * 0.08)
                aug_crops.append(ref_crop_bgr[dy : h - dy, dx : w - dx])
            color_hist = self.extract_color_hist(ref_crop_bgr)

        embeddings = self.encode_crops(aug_crops)
        return embeddings, color_hist

    def encode_crops(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Batch-encode BGR crops into L2-normalized float32 embeddings of shape (N, D)."""
        if not crops_bgr:
            return np.zeros((0, 384), dtype=np.float32)
        batch = self._preprocess_batch(crops_bgr)
        with torch.inference_mode():
            feats = self.model(batch)
            feats = F.normalize(feats.float(), p=2, dim=-1)
        return feats.cpu().numpy()

    def extract_batch_features(
        self,
        frame_bgr: np.ndarray,
        boxes: list[BBox],
        need_color: bool = True,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Extract DINOv2 embeddings (single GPU batch) and optional HSV histograms for all boxes."""
        if not boxes:
            return np.zeros((0, 384), dtype=np.float32), None

        img_h, img_w = frame_bgr.shape[:2]
        crops: list[np.ndarray] = []
        for box in boxes:
            x1, y1, x2, y2 = box.as_int_xyxy(img_w, img_h)
            crop = frame_bgr[y1:y2, x1:x2]
            if crop.size == 0:
                crop = np.zeros((16, 16, 3), dtype=np.uint8)
            crops.append(crop)

        embeddings = self.encode_crops(crops)
        cand_hists = np.stack([self.extract_color_hist(c) for c in crops], axis=0) if need_color else None
        return embeddings, cand_hists

    @staticmethod
    def score_from_features(
        embeddings: np.ndarray,
        cand_hists: Optional[np.ndarray],
        ref_prototypes: np.ndarray,
        ref_color_hists: Optional[np.ndarray],
        color_weight: float = 0.18,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute visual_sims, color_sims, and combined scores from pre-extracted features."""
        if len(embeddings) == 0:
            empty = np.zeros((0,), dtype=np.float32)
            return empty, empty, empty

        sim_matrix = np.matmul(embeddings, ref_prototypes.T)
        visual_sims = np.clip(sim_matrix.max(axis=1), 0.0, 1.0)

        if cand_hists is not None and ref_color_hists is not None and color_weight > 0.0:
            ref_h = ref_color_hists[None, :] if ref_color_hists.ndim == 1 else ref_color_hists
            color_mat = np.matmul(cand_hists, ref_h.T)
            color_sims = np.clip(color_mat.max(axis=1), 0.0, 1.0).astype(np.float32)
            combined = (1.0 - color_weight) * visual_sims + color_weight * color_sims
        else:
            color_sims = np.zeros_like(visual_sims)
            combined = visual_sims.copy()

        return visual_sims, color_sims, combined

    def score_candidates(
        self,
        frame_bgr: np.ndarray,
        boxes: list[BBox],
        ref_prototypes: np.ndarray,
        ref_color_hists: Optional[np.ndarray] = None,
        color_weight: float = 0.18,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute visual similarity, color similarity, combined score, and embeddings."""
        need_color = ref_color_hists is not None and color_weight > 0.0
        embeddings, cand_hists = self.extract_batch_features(frame_bgr, boxes, need_color=need_color)
        visual_sims, color_sims, combined = self.score_from_features(
            embeddings, cand_hists, ref_prototypes, ref_color_hists, color_weight
        )
        return visual_sims, color_sims, combined, embeddings
