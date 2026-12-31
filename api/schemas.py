from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class TaskCreateRequest(BaseModel):
    name: str = Field("", max_length=60, description="Display name for the live stream task")
    task_id: Optional[str] = Field(None, max_length=32, description="Optional custom task ID")


class StreamStartRequest(BaseModel):
    input_url: str = Field(..., description="Source RTMP/RTSP URL or local video file path")
    output_url: str = Field("", description="Optional target RTMP URL")
    output_fps: int = Field(25, ge=5, le=60)
    enable_push: bool = Field(False, description="Whether to immediately start RTMP pushing")


class PushStartRequest(BaseModel):
    output_url: str = Field(..., description="Target RTMP URL to publish annotated stream")
    output_fps: int = Field(25, ge=5, le=60)


class TargetCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60, description="Name for the new target slot")


class TargetTextPromptRequest(BaseModel):
    text_prompt: str = Field("", max_length=200, description="Open-vocabulary English prompt(s), comma-separated")


class TargetToggleRequest(BaseModel):
    enabled: bool = Field(..., description="Enable or pause tracking for this target slot")


class ProfileSaveRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=60, description="Display name for the saved target profile")
    task_id: str = Field("default", description="Source task ID")
    target_id: Optional[str] = Field(None, description="Specific target slot ID to save (defaults to first)")


class ProfileLoadRequest(BaseModel):
    replace_all: bool = Field(False, description="True to replace all existing targets; False to add as new slot")


class ParamsUpdateRequest(BaseModel):
    sim_high_thresh: Optional[float] = Field(None, ge=0.2, le=0.98)
    sim_low_thresh: Optional[float] = Field(None, ge=0.1, le=0.95)
    yoloe_conf: Optional[float] = Field(None, ge=0.02, le=0.90)
    detect_interval: Optional[int] = Field(None, ge=1, le=10)
    color_weight: Optional[float] = Field(None, ge=0.0, le=0.6)
    enable_sahi_fallback: Optional[bool] = None
    debug_overlay: Optional[bool] = None


class AlertConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    webhook_url: Optional[str] = None
    cooldown_sec: Optional[float] = Field(None, ge=0.5, le=300.0)
    dwell_sec: Optional[float] = Field(None, ge=0.5, le=300.0)
    include_snapshot: Optional[bool] = None
    events: Optional[list[str]] = None
