"""
VAD Server Application Package.
"""

from app.config import settings
from app.model import get_model, load_model, get_device, is_model_loaded
from app.processor import get_processor, VADProcessor, StreamProcessor

__all__ = [
    "settings",
    "get_model",
    "load_model",
    "get_device",
    "is_model_loaded",
    "get_processor",
    "VADProcessor",
    "StreamProcessor",
]
