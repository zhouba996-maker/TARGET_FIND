from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .types import BBox, Detection, TrackedObject


def compute_iou_matrix(boxes_a: list[BBox], boxes_b: list[BBox]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    a = np.array([[b.x1, b.y1, b.x2, b.y2] for b in boxes_a], dtype=np.float32)
    b = np.array([[x.x1, x.y1, x.x2, x.y2] for x in boxes_b], dtype=np.float32)

    xx1 = np.maximum(a[:, None, 0], b[None, :, 0])
    yy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    xx2 = np.minimum(a[:, None, 2], b[None, :, 2])
    yy2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter_w = np.maximum(0.0, xx2 - xx1)
    inter_h = np.maximum(0.0, yy2 - yy1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter + 1e-6
    return inter / union


class SparseOpticalFlowGMC:
    """Global Motion Compensation (GMC) via sparse Lucas-Kanade optical flow.

    Estimates frame-to-frame 2D similarity/affine transform (translation, rotation, scale)
    caused by drone camera motion, so predicted track boxes move coherently with the camera.
    """

    def __init__(self, downscale: float = 0.5, max_corners: int = 180):
        self.downscale = downscale
        self.max_corners = max_corners
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._prev_gray = None
        self._prev_pts = None

    def compute(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Return 2x3 affine warp matrix mapping prev frame coords -> current frame coords."""
        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        small_w = max(64, int(w * self.downscale))
        small_h = max(64, int(h * self.downscale))
        small = cv2.resize(frame_bgr, (small_w, small_h), interpolation=cv2.INTER_LINEAR)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) < 12:
            self._prev_gray = gray
            self._prev_pts = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=self.max_corners,
                qualityLevel=0.01,
                minDistance=8,
                blockSize=3,
            )
            return identity

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._prev_pts,
            None,
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03),
        )

        warp = identity
        if next_pts is not None and status is not None:
            valid = status.reshape(-1) == 1
            src = self._prev_pts[valid].reshape(-1, 2)
            dst = next_pts[valid].reshape(-1, 2)
            if len(src) >= 8:
                matrix, inliers = cv2.estimateAffinePartial2D(
                    src,
                    dst,
                    method=cv2.RANSAC,
                    ransacReprojThreshold=3.0,
                    maxIters=200,
                )
                if matrix is not None and inliers is not None and int(inliers.sum()) >= 6:
                    # Rescale translation components back to original frame coordinates
                    scale_inv = 1.0 / self.downscale
                    matrix = matrix.astype(np.float32)
                    matrix[0, 2] *= scale_inv
                    matrix[1, 2] *= scale_inv
                    # Sanity check: reject extreme scale/translation spikes
                    scale_est = math.hypot(matrix[0, 0], matrix[1, 0])
                    if 0.85 <= scale_est <= 1.15:
                        warp = matrix

        self._prev_gray = gray
        self._prev_pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=8,
            blockSize=3,
        )
        return warp


class SimpleBoxKalman:
    """Constant-velocity Kalman filter for [cx, cy, w, h, vx, vy, vw, vh]."""

    def __init__(self, bbox: BBox):
        self.x = np.array(
            [bbox.cx, bbox.cy, max(4.0, bbox.width), max(4.0, bbox.height), 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )
        self.P = np.diag([25.0, 25.0, 25.0, 25.0, 100.0, 100.0, 50.0, 50.0]).astype(np.float32)
        self.F = np.eye(8, dtype=np.float32)
        for i in range(4):
            self.F[i, i + 4] = 1.0
        self.H = np.zeros((4, 8), dtype=np.float32)
        for i in range(4):
            self.H[i, i] = 1.0
        self.Q = np.diag([2.0, 2.0, 2.0, 2.0, 6.0, 6.0, 2.0, 2.0]).astype(np.float32)
        self.R = np.diag([10.0, 10.0, 15.0, 15.0]).astype(np.float32)

    def apply_gmc(self, warp: np.ndarray) -> None:
        """Transform state center & scale using 2x3 affine camera motion matrix."""
        cx, cy, w, h = self.x[0], self.x[1], self.x[2], self.x[3]
        new_cx = warp[0, 0] * cx + warp[0, 1] * cy + warp[0, 2]
        new_cy = warp[1, 0] * cx + warp[1, 1] * cy + warp[1, 2]
        scale = math.hypot(warp[0, 0], warp[1, 0])
        self.x[0] = new_cx
        self.x[1] = new_cy
        self.x[2] = max(4.0, w * scale)
        self.x[3] = max(4.0, h * scale)
        # Rotate velocity vector slightly with camera rotation
        vx, vy = self.x[4], self.x[5]
        self.x[4] = warp[0, 0] * vx + warp[0, 1] * vy
        self.x[5] = warp[1, 0] * vx + warp[1, 1] * vy

    def predict(self) -> BBox:
        # Damp velocity slightly to avoid runaway drift during coasting
        self.x[4:8] *= 0.85
        self.x = self.F @ self.x
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.to_bbox()

    def update(self, bbox: BBox) -> BBox:
        z = np.array([bbox.cx, bbox.cy, max(4.0, bbox.width), max(4.0, bbox.height)], dtype=np.float32)
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.x[2] = max(4.0, self.x[2])
        self.x[3] = max(4.0, self.x[3])
        self.P = (np.eye(8, dtype=np.float32) - K @ self.H) @ self.P
        return self.to_bbox()

    def to_bbox(self) -> BBox:
        cx, cy, w, h = float(self.x[0]), float(self.x[1]), float(self.x[2]), float(self.x[3])
        return BBox(cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h)


@dataclass
class _Track:
    track_id: int
    kf: SimpleBoxKalman
    score: float
    det_conf: float
    visual_sim: float
    color_sim: float = 0.0
    target_id: str = ""
    target_name: str = "Target"
    color_bgr: tuple[int, int, int] = (80, 230, 0)
    embedding: Optional[np.ndarray] = None
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    confirmed: bool = False

    def smooth_embedding(self, emb: Optional[np.ndarray], momentum: float = 0.85) -> None:
        if emb is None:
            return
        if self.embedding is None:
            self.embedding = emb.copy()
        else:
            blended = momentum * self.embedding + (1.0 - momentum) * emb
            norm = np.linalg.norm(blended) + 1e-8
            self.embedding = blended / norm


class DroneGMCTracker:
    """Multi-target tracker tailored for moving drone video.

    Combines:
    - Sparse Optical Flow GMC (Global Motion Compensation)
    - Kalman box prediction
    - Dual-threshold hysteresis (high threshold to spawn, lower threshold to sustain)
    - IoU + appearance cosine distance Hungarian assignment
    """

    def __init__(
        self,
        enable_gmc: bool = True,
        min_hits: int = 2,
        max_age: int = 12,
        iou_thresh: float = 0.20,
        high_score_thresh: float = 0.62,
        low_score_thresh: float = 0.48,
    ):
        self.enable_gmc = enable_gmc
        self.min_hits = max(1, min_hits)
        self.max_age = max(1, max_age)
        self.iou_thresh = iou_thresh
        self.high_score_thresh = high_score_thresh
        self.low_score_thresh = low_score_thresh

        self._gmc = SparseOpticalFlowGMC()
        self._tracks: list[_Track] = []
        self._next_id: int = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._gmc.reset()
        self._next_id = 1

    def update_thresholds(self, high_thresh: float, low_thresh: float) -> None:
        self.high_score_thresh = high_thresh
        self.low_score_thresh = min(low_thresh, high_thresh)

    def predict_only(
        self,
        frame_bgr: np.ndarray,
        precomputed_warp: Optional[np.ndarray] = None,
    ) -> list[TrackedObject]:
        """Run GMC + Kalman propagation on non-detection frames for smooth 25-30fps output."""
        img_h, img_w = frame_bgr.shape[:2]
        if precomputed_warp is not None:
            warp = precomputed_warp
        else:
            warp = self._gmc.compute(frame_bgr) if self.enable_gmc else None

        for trk in self._tracks:
            if warp is not None:
                trk.kf.apply_gmc(warp)
            trk.kf.predict()
            trk.age += 1
            trk.time_since_update += 1

        self._prune_dead(img_w, img_h)
        return self._export_tracks(img_w, img_h)

    def update(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        precomputed_warp: Optional[np.ndarray] = None,
    ) -> list[TrackedObject]:
        """Run GMC + Kalman prediction and associate with new visual detections."""
        img_h, img_w = frame_bgr.shape[:2]
        if precomputed_warp is not None:
            warp = precomputed_warp
        else:
            warp = self._gmc.compute(frame_bgr) if self.enable_gmc else None

        for trk in self._tracks:
            if warp is not None:
                trk.kf.apply_gmc(warp)
            trk.kf.predict()
            trk.age += 1
            trk.time_since_update += 1

        # Partition detections by dual-threshold hysteresis
        high_dets = [d for d in detections if d.combined_score >= self.high_score_thresh]
        low_dets = [
            d for d in detections
            if self.low_score_thresh <= d.combined_score < self.high_score_thresh
        ]

        unmatched_tracks = list(range(len(self._tracks)))
        unmatched_high = list(range(len(high_dets)))

        # Stage 1: match all active tracks with high-confidence detections
        if unmatched_tracks and unmatched_high:
            matched_pairs, unmatched_tracks, unmatched_high = self._associate(
                unmatched_tracks, high_dets
            )
            for t_idx, d_idx in matched_pairs:
                self._apply_match(self._tracks[t_idx], high_dets[d_idx])

        # Stage 2: match remaining confirmed tracks with lower-confidence detections (anti-flicker)
        confirmed_unmatched = [i for i in unmatched_tracks if self._tracks[i].confirmed]
        if confirmed_unmatched and low_dets:
            matched_pairs_2, rem_conf, _ = self._associate(confirmed_unmatched, low_dets)
            matched_t_set = {t_idx for t_idx, _ in matched_pairs_2}
            for t_idx, d_idx in matched_pairs_2:
                self._apply_match(self._tracks[t_idx], low_dets[d_idx])
            unmatched_tracks = [i for i in unmatched_tracks if i not in matched_t_set]

        # Stage 3: spawn new tentative tracks only from unmatched high-confidence detections
        # that do not significantly overlap or nest inside an already-tracked target
        for d_idx in unmatched_high:
            det = high_dets[d_idx]
            if self._overlaps_existing_track(det.bbox, iou_thresh=0.35, contain_thresh=0.65):
                continue
            trk = _Track(
                track_id=self._next_id,
                kf=SimpleBoxKalman(det.bbox),
                score=det.combined_score,
                det_conf=det.det_conf,
                visual_sim=det.visual_sim,
                color_sim=det.color_sim,
                target_id=det.target_id,
                target_name=det.target_name,
                color_bgr=det.color_bgr,
                embedding=det.embedding.copy() if det.embedding is not None else None,
                hits=1,
                confirmed=(self.min_hits <= 1),
            )
            self._next_id += 1
            self._tracks.append(trk)

        self._deduplicate_tracks(iou_thresh=0.40, contain_thresh=0.70)
        self._prune_dead(img_w, img_h)
        return self._export_tracks(img_w, img_h)

    @staticmethod
    def _box_overlap(a: BBox, b: BBox) -> tuple[float, float]:
        """Return (IoU, IoMin/containment) between two boxes."""
        xx1 = max(a.x1, b.x1)
        yy1 = max(a.y1, b.y1)
        xx2 = min(a.x2, b.x2)
        yy2 = min(a.y2, b.y2)
        inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
        if inter <= 0.0:
            return 0.0, 0.0
        union = a.area + b.area - inter + 1e-6
        min_area = min(a.area, b.area) + 1e-6
        return inter / union, inter / min_area

    def _overlaps_existing_track(
        self,
        bbox: BBox,
        iou_thresh: float = 0.35,
        contain_thresh: float = 0.65,
    ) -> bool:
        for trk in self._tracks:
            iou, contain = self._box_overlap(bbox, trk.kf.to_bbox())
            if iou >= iou_thresh or contain >= contain_thresh:
                return True
        return False

    def _deduplicate_tracks(
        self,
        iou_thresh: float = 0.40,
        contain_thresh: float = 0.70,
    ) -> None:
        """Suppress duplicate overlapping/nested tracks on the same physical object."""
        if len(self._tracks) <= 1:
            return
        # Keep the most mature / freshest / highest-scoring track first
        ordered = sorted(
            self._tracks,
            key=lambda t: (int(t.confirmed), int(t.time_since_update == 0), t.hits, t.score),
            reverse=True,
        )
        kept: list[_Track] = []
        for trk in ordered:
            tbox = trk.kf.to_bbox()
            is_dup = False
            for ktrk in kept:
                iou, contain = self._box_overlap(tbox, ktrk.kf.to_bbox())
                if iou >= iou_thresh or contain >= contain_thresh:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(trk)
        self._tracks = kept

    def _associate(
        self,
        track_indices: list[int],
        detections: list[Detection],
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        trk_boxes = [self._tracks[i].kf.to_bbox() for i in track_indices]
        det_boxes = [d.bbox for d in detections]
        iou_mat = compute_iou_matrix(trk_boxes, det_boxes)

        cost = 1.0 - iou_mat
        # Blend appearance similarity when embeddings are available
        for r, t_idx in enumerate(track_indices):
            t_emb = self._tracks[t_idx].embedding
            if t_emb is None:
                continue
            for c, det in enumerate(detections):
                if det.embedding is not None:
                    app_sim = float(np.clip(np.dot(t_emb, det.embedding), 0.0, 1.0))
                    cost[r, c] = 0.65 * (1.0 - iou_mat[r, c]) + 0.35 * (1.0 - app_sim)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: list[tuple[int, int]] = []
        matched_rows = set()
        matched_cols = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self.iou_thresh or cost[r, c] <= 0.62:
                matched.append((track_indices[r], c))
                matched_rows.add(r)
                matched_cols.add(c)

        unmatched_tracks = [track_indices[r] for r in range(len(track_indices)) if r not in matched_rows]
        unmatched_dets = [c for c in range(len(detections)) if c not in matched_cols]
        return matched, unmatched_tracks, unmatched_dets

    def _apply_match(self, trk: _Track, det: Detection) -> None:
        trk.kf.update(det.bbox)
        trk.score = 0.6 * det.combined_score + 0.4 * trk.score
        trk.det_conf = det.det_conf
        trk.visual_sim = det.visual_sim
        trk.color_sim = det.color_sim
        trk.target_id = det.target_id
        trk.target_name = det.target_name
        trk.color_bgr = det.color_bgr
        trk.smooth_embedding(det.embedding)
        trk.hits += 1
        trk.time_since_update = 0
        if trk.hits >= self.min_hits:
            trk.confirmed = True

    def _prune_dead(self, img_w: int, img_h: int) -> None:
        alive: list[_Track] = []
        for trk in self._tracks:
            max_miss = self.max_age if trk.confirmed else max(2, self.min_hits)
            if trk.time_since_update > max_miss:
                continue
            box = trk.kf.to_bbox()
            # Drop tracks that drifted completely outside frame
            if box.x2 <= 0 or box.y2 <= 0 or box.x1 >= img_w or box.y1 >= img_h:
                continue
            alive.append(trk)
        self._tracks = alive

    def _export_tracks(self, img_w: int, img_h: int) -> list[TrackedObject]:
        results: list[TrackedObject] = []
        for trk in self._tracks:
            if not trk.confirmed:
                continue
            state = "CONFIRMED" if trk.time_since_update == 0 else "COASTING"
            results.append(
                TrackedObject(
                    track_id=trk.track_id,
                    bbox=trk.kf.to_bbox().clip(img_w, img_h),
                    score=trk.score,
                    det_conf=trk.det_conf,
                    visual_sim=trk.visual_sim,
                    color_sim=trk.color_sim,
                    state=state,
                    hits=trk.hits,
                    time_since_update=trk.time_since_update,
                    target_id=trk.target_id,
                    target_name=trk.target_name,
                    color_bgr=trk.color_bgr,
                )
            )
        return results
