from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

from core.types import DebugCandidate, PipelineStats, TargetSlot, TrackedObject


def _draw_dashed_rect(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, dash * 2):
        cv2.line(img, (x, y1), (min(x + dash, x2), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x + dash, x2), y2), color, thickness)
    for y in range(y1, y2, dash * 2):
        cv2.line(img, (x1, y), (x1, min(y + dash, y2)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y + dash, y2)), color, thickness)


def draw_overlay(
    frame_bgr: np.ndarray,
    tracks: list[TrackedObject],
    stats: PipelineStats,
    targets: Optional[list[TargetSlot]] = None,
    debug_candidates: Optional[list[DebugCandidate]] = None,
    show_debug: bool = False,
) -> np.ndarray:
    """Draw multi-target boxes, optional in-box diagnostic overlays, HUD bar, and target thumbnails."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # 1. Optional diagnostic rejected/tentative candidates (gray dashed boxes)
    if show_debug and debug_candidates:
        for cand in debug_candidates:
            if cand.passed:
                continue
            x1, y1, x2, y2 = cand.bbox.as_int_xyxy(w, h)
            _draw_dashed_rect(canvas, (x1, y1), (x2, y2), (165, 175, 185), thickness=1, dash=6)
            diag_txt = f"LOW {cand.combined_score:.2f} (D:{cand.visual_sim:.2f} C:{cand.color_sim:.2f})"
            cv2.putText(
                canvas,
                diag_txt,
                (x1 + 2, max(14, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (190, 200, 210),
                1,
                cv2.LINE_AA,
            )

    # 2. Draw confirmed / coasting multi-target tracks
    for trk in tracks:
        x1, y1, x2, y2 = trk.bbox.as_int_xyxy(w, h)
        is_coasting = trk.state == "COASTING"
        base_color = trk.color_bgr if trk.color_bgr else (80, 230, 0)
        color = (0, 195, 255) if is_coasting else base_color
        thickness = 2 if is_coasting else 3

        if is_coasting:
            _draw_dashed_rect(canvas, (x1, y1), (x2, y2), color, thickness=2, dash=10)
        else:
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        # Corner brackets
        corner = max(8, min(20, (x2 - x1) // 4, (y2 - y1) // 4))
        cv2.line(canvas, (x1, y1), (x1 + corner, y1), color, thickness + 1)
        cv2.line(canvas, (x1, y1), (x1, y1 + corner), color, thickness + 1)
        cv2.line(canvas, (x2, y2), (x2 - corner, y2), color, thickness + 1)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner), color, thickness + 1)

        # Safe ASCII label for OpenCV putText (fallback to TargetID if non-ASCII)
        safe_name = trk.target_name if trk.target_name.isascii() else f"T-{trk.target_id[:4]}"
        tag = f"{safe_name} #{trk.track_id} {trk.score:.2f}"
        if is_coasting:
            tag += " [PRED]"

        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        ty = max(th + 6, y1 - 4)
        cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 4, ty - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        # In-box real-time diagnostic strip when debug mode is enabled
        if show_debug:
            diag = f"D:{trk.visual_sim:.2f} C:{trk.color_sim:.2f} DET:{trk.det_conf:.2f} H:{trk.hits}"
            (dw, dh), _ = cv2.getTextSize(diag, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            by = min(h - 4, y2 + dh + 6)
            bx1 = x1
            bx2 = min(w - 2, x1 + dw + 8)
            cv2.rectangle(canvas, (bx1, by - dh - 5), (bx2, by + 2), (18, 22, 28), -1)
            cv2.putText(
                canvas,
                diag,
                (bx1 + 4, by - 1),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (230, 240, 250),
                1,
                cv2.LINE_AA,
            )

    # 3. Top-right active target thumbnails strip (up to 4 compact thumbnails)
    if targets:
        active_list = [t for t in targets if t.enabled and t.ref_crop_bgr is not None][:4]
        pad = 10
        thumb_sz = min(68, max(44, w // 14))
        cur_x = w - pad
        for slot in reversed(active_list):
            crop = slot.ref_crop_bgr
            if crop is None or crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            scale = thumb_sz / max(ch, cw)
            tw, th = max(20, int(cw * scale)), max(20, int(ch * scale))
            thumb = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)

            tx1 = cur_x - tw
            ty1 = pad + 16
            if tx1 > 10 and ty1 + th < h:
                cv2.rectangle(canvas, (tx1 - 2, ty1 - 16), (tx1 + tw + 2, ty1 + th + 2), (18, 20, 26), -1)
                cv2.rectangle(canvas, (tx1 - 2, ty1 - 16), (tx1 + tw + 2, ty1 + th + 2), slot.color_bgr, 2)
                lbl = f"V{slot.view_count}"
                cv2.putText(
                    canvas,
                    lbl,
                    (tx1 + 2, ty1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    slot.color_bgr,
                    1,
                    cv2.LINE_AA,
                )
                canvas[ty1 : ty1 + th, tx1 : tx1 + tw] = thumb
                cur_x = tx1 - 8

    return canvas
