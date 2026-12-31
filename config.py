from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
PROFILES_DIR = BASE_DIR / "profiles"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
PROFILES_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class AppConfig:
    # Server
    host: str = os.getenv("TF_HOST", "0.0.0.0")
    port: int = int(os.getenv("TF_PORT", "9000"))

    # Device & precision
    device: str = os.getenv("TF_DEVICE", "cuda:0")
    use_fp16: bool = os.getenv("TF_FP16", "true").lower() == "true"

    # Models
    yoloe_weights: str = os.getenv("TF_YOLOE_WEIGHTS", str(WEIGHTS_DIR / "yoloe-11s-seg.pt"))
    sam_weights: str = os.getenv("TF_SAM_WEIGHTS", str(WEIGHTS_DIR / "mobile_sam.pt"))
    dinov2_model_name: str = os.getenv("TF_DINOV2_MODEL", "vit_small_patch14_dinov2.lvd142m")
    dinov2_img_size: int = int(os.getenv("TF_DINOV2_IMG_SIZE", "224"))

    # Detection & Matching defaults
    detect_interval: int = int(os.getenv("TF_DETECT_INTERVAL", "2"))
    yoloe_conf: float = float(os.getenv("TF_YOLOE_CONF", "0.12"))
    yoloe_iou: float = float(os.getenv("TF_YOLOE_IOU", "0.50"))
    yoloe_imgsz: int = int(os.getenv("TF_YOLOE_IMGSZ", "640"))
    max_proposals: int = int(os.getenv("TF_MAX_PROPOSALS", "16"))

    # Similarity thresholds (dual-threshold hysteresis)
    sim_high_thresh: float = float(os.getenv("TF_SIM_HIGH", "0.62"))
    sim_low_thresh: float = float(os.getenv("TF_SIM_LOW", "0.48"))
    color_weight: float = float(os.getenv("TF_COLOR_WEIGHT", "0.18"))
    enable_sahi_fallback: bool = os.getenv("TF_ENABLE_SAHI", "true").lower() == "true"
    sahi_interval_frames: int = int(os.getenv("TF_SAHI_INTERVAL", "20"))

    # Tracking (Drone GMC + Kalman)
    enable_gmc: bool = os.getenv("TF_ENABLE_GMC", "true").lower() == "true"
    track_min_hits: int = int(os.getenv("TF_TRACK_MIN_HITS", "2"))
    track_max_age: int = int(os.getenv("TF_TRACK_MAX_AGE", "12"))
    track_iou_thresh: float = float(os.getenv("TF_TRACK_IOU_THRESH", "0.20"))

    # Stream defaults (RTMP)
    default_input_url: str = os.getenv("TF_INPUT_URL", "rtmp://127.0.0.1:1935/live/raw")
    default_output_url: str = os.getenv("TF_OUTPUT_URL", "rtmp://127.0.0.1:1935/live/ai")
    output_fps: int = int(os.getenv("TF_OUTPUT_FPS", "25"))
    output_bitrate: str = os.getenv("TF_OUTPUT_BITRATE", "3500k")
    prefer_nvenc: bool = os.getenv("TF_PREFER_NVENC", "true").lower() == "true"


config = AppConfig()
