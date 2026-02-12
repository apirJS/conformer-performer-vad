"""
Pydantic schemas for VAD API requests and responses.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any


class SmoothingConfig(BaseModel):
    """Smoothing configuration for VAD processing."""
    threshold: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Confidence threshold (0.0-1.0) to mark a frame as speech"
    )
    min_speech_duration_ms: Optional[int] = Field(
        default=None,
        ge=0,
        description="Ignore speech bursts shorter than this (ms)"
    )
    min_silence_duration_ms: Optional[int] = Field(
        default=None,
        ge=0,
        description="Merge speech segments if silence is shorter than this (ms)"
    )
    speech_pad_ms: Optional[int] = Field(
        default=None,
        ge=0,
        description="Padding to add at start/end of each segment (ms)"
    )


class SpeechSegment(BaseModel):
    """A detected speech segment with start and end times."""
    start: float = Field(..., description="Start time in seconds")
    end: float = Field(..., description="End time in seconds")
    probability: Optional[float] = Field(default=None, description="Average speech probability for this segment")


class FileResult(BaseModel):
    """Result for a single processed audio file."""
    filename: str = Field(..., description="Original filename")
    duration: float = Field(..., description="Audio duration in seconds")
    segments: List[SpeechSegment] = Field(
        default_factory=list,
        description="List of detected speech segments"
    )
    speech_ratio: float = Field(
        default=0.0,
        description="Ratio of speech to total duration"
    )
    inference_time_ms: float = Field(
        default=0.0,
        description="Model inference time in milliseconds"
    )
    chunk_paths: Optional[List[str]] = Field(
        default=None,
        description="Paths to saved audio chunks (if saved)"
    )


class DetectionResponse(BaseModel):
    """Response for the /detect endpoint."""
    task_id: str = Field(..., description="Unique task identifier")
    config: Dict[str, Any] = Field(
        ...,
        description="Configuration used for this detection"
    )
    results: List[FileResult] = Field(
        default_factory=list,
        description="Results for each processed file"
    )
    gpu_memory_mb: Optional[float] = Field(
        default=None,
        description="GPU memory used during inference (MB), null if CPU mode"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(default="healthy")
    model_loaded: bool = Field(default=False)
    device: str = Field(default="unknown")
    model_name: str = Field(default="unknown", description="Current model name: 'small' or 'full'")
    model_params: int = Field(default=0, description="Number of model parameters")


class ModelSwitchRequest(BaseModel):
    """Request to switch VAD model."""
    model: str = Field(..., description="Model to switch to: 'small' or 'full'")


class StreamConfigMessage(BaseModel):
    """WebSocket message for configuring stream."""
    action: str = Field(..., description="Action type: 'config', 'start', 'stop'")
    threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_speech_duration_ms: Optional[int] = Field(default=None, ge=0)
    min_silence_duration_ms: Optional[int] = Field(default=None, ge=0)
    speech_pad_ms: Optional[int] = Field(default=None, ge=0)


class StreamResultMessage(BaseModel):
    """WebSocket message for streaming results."""
    type: str = Field(..., description="Message type: 'result', 'error', 'status'")
    timestamp: float = Field(..., description="Message timestamp")
    is_speech: Optional[bool] = Field(default=None, description="Current speech detection result")
    probability: Optional[float] = Field(default=None, description="Speech probability")
    segments: Optional[List[SpeechSegment]] = Field(default=None, description="Detected segments in buffer")
    message: Optional[str] = Field(default=None, description="Status or error message")


class DownloadRequest(BaseModel):
    """Request for downloading detection results."""
    task_id: str = Field(..., description="Task ID to download results for")
    format: str = Field(
        default="csv",
        description="Output format: 'csv', 'json', 'zip', 'wav'"
    )
    file_index: Optional[int] = Field(
        default=None,
        description="Specific file index to download (for wav/zip)"
    )


class DeviceSwitchRequest(BaseModel):
    """Request to switch computation device."""
    device: str = Field(..., description="Target device: 'cpu' or 'cuda'")
