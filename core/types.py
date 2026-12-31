from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# Distinct high-contrast BGR colors assigned to concurrent target slots
TARGET_PALETTE_BGR: list[tuple[int, int, int]] = [
    (80, 230, 0),     # Emerald Green
    (255, 165, 30),   # Sky Blue
    (0, 210, 255),    # Amber Gold
    (220, 80, 255),   # Magenta
    (255, 230, 0),    # Cyan
    (60, 95, 255),    # Coral Red
]


def bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


@dataclass
class BBox:
    """Axis-aligned bounding box in pixel coordinates [x1, y1, x2, y2]."""
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def as_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)

    def as_int_xyxy(self, img_w: int, img_h: int) -> tuple[int, int, int, int]:
        x1 = max(0, min(int(round(self.x1)), img_w - 1))
        y1 = max(0, min(int(round(self.y1)), img_h - 1))
        x2 = max(x1 + 1, min(int(round(self.x2)), img_w))
        y2 = max(y1 + 1, min(int(round(self.y2)), img_h))
        return (x1, y1, x2, y2)

    def clip(self, img_w: int, img_h: int) -> "BBox":
        return BBox(
            x1=max(0.0, min(self.x1, float(img_w - 1))),
            y1=max(0.0, min(self.y1, float(img_h - 1))),
            x2=max(0.0, min(self.x2, float(img_w))),
            y2=max(0.0, min(self.y2, float(img_h))),
        )


@dataclass
class Detection:
    """Single candidate detection with visual similarity score."""
    bbox: BBox
    det_conf: float
    visual_sim: float = 0.0
    color_sim: float = 0.0
    combined_score: float = 0.0
    embedding: Optional[np.ndarray] = None
    target_id: str = ""
    target_name: str = "Target"
    color_bgr: tuple[int, int, int] = (80, 230, 0)


@dataclass
class DebugCandidate:
    """Diagnostic candidate box (including rejected low-score proposals) for debug overlay."""
    bbox: BBox
    target_id: str
    target_name: str
    color_bgr: tuple[int, int, int]
    det_conf: float
    visual_sim: float
    color_sim: float
    combined_score: float
    passed: bool


@dataclass
class TrackedObject:
    """Confirmed or coasting tracked target output."""
    track_id: int
    bbox: BBox
    score: float
    det_conf: float
    visual_sim: float
    color_sim: float
    state: str  # "CONFIRMED" | "COASTING"
    hits: int
    time_since_update: int
    target_id: str = ""
    target_name: str = "Target"
    color_bgr: tuple[int, int, int] = (80, 230, 0)


@dataclass
class ReferenceView:
    """Single user-annotated angle/view of a reference target."""
    view_id: str
    created_at: float = field(default_factory=time.time)
    mode: str = "mask"  # "mask" | "bbox"
    ref_crop_bgr: Optional[np.ndarray] = None
    ref_bbox: Optional[BBox] = None
    dino_prototypes: Optional[np.ndarray] = None
    color_hist: Optional[np.ndarray] = None
    yoloe_vpe: Optional[object] = None


@dataclass
class TargetSlot:
    """One concurrent tracked target category supporting visual views, open-vocabulary text prompt, or hybrid."""
    target_id: str
    name: str
    color_bgr: tuple[int, int, int]
    created_at: float = field(default_factory=time.time)
    enabled: bool = True
    source_profile_id: Optional[str] = None
    text_prompt: str = ""
    text_pe: Optional[object] = None
    views: list[ReferenceView] = field(default_factory=list)
    ref_crop_bgr: Optional[np.ndarray] = None
    dino_prototypes: Optional[np.ndarray] = None
    color_hists: Optional[np.ndarray] = None
    yoloe_vpe: Optional[object] = None

    @property
    def view_count(self) -> int:
        return len(self.views)

    @property
    def has_prompt(self) -> bool:
        return (len(self.views) > 0) or (self.text_pe is not None)

    @property
    def prompt_mode(self) -> str:
        has_v = len(self.views) > 0
        has_t = self.text_pe is not None
        if has_v and has_t:
            return "hybrid"
        if has_t:
            return "text"
        if has_v:
            return "visual"
        return "empty"


# Backward-compatible alias
TargetTemplate = TargetSlot


@dataclass
class PipelineStats:
    task_id: str = "default"
    task_name: str = "默认无人机流"
    running: bool = False
    pushing: bool = False
    debug_overlay: bool = False
    has_template: bool = False
    target_count: int = 0
    view_count: int = 0
    input_url: str = ""
    output_url: str = ""
    input_fps: float = 0.0
    output_fps: float = 0.0
    infer_ms: float = 0.0
    gmc_ms: float = 0.0
    active_tracks: int = 0
    total_frames: int = 0
    dropped_frames: int = 0
    alert_count: int = 0
    last_error: str = ""
    encoder_name: str = ""
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "task_name": self.task_name,
            "running": self.running,
            "pushing": self.pushing,
            "debug_overlay": self.debug_overlay,
            "has_template": self.has_template,
            "target_count": self.target_count,
            "view_count": self.view_count,
            "input_url": self.input_url,
            "output_url": self.output_url,
            "input_fps": round(self.input_fps, 1),
            "output_fps": round(self.output_fps, 1),
            "infer_ms": round(self.infer_ms, 1),
            "gmc_ms": round(self.gmc_ms, 1),
            "active_tracks": self.active_tracks,
            "total_frames": self.total_frames,
            "dropped_frames": self.dropped_frames,
            "alert_count": self.alert_count,
            "last_error": self.last_error,
            "encoder_name": self.encoder_name,
            "updated_at": self.updated_at,
        }
