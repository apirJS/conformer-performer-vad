"""
Configuration module for VAD server.
Uses pydantic-settings for environment variable management.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field
from functools import lru_cache
from pathlib import Path


class Settings(BaseSettings):
    """
    Global settings for the VAD server.
    All values can be overridden via environment variables with VAD_ prefix.
    """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
    )

    # Device configuration (prioritize GPU)
    VAD_DEVICE: str = Field(
        default="auto",
        description="Device to run inference on: 'auto', 'cuda', or 'cpu'"
    )

    # Model configuration (default to full model)
    VAD_MODEL_PATH: str = Field(
        default="models/full.pth",
        description="Path to the trained VAD model weights"
    )

    # Model architecture (must match trained model)
    # The "full" model uses d_model=128, n_heads=4, nb_features=64
    # The "small" model uses d_model=64, n_heads=2, nb_features=32
    VAD_D_MODEL: int = Field(default=128, description="Model dimension")
    VAD_D_FF: int = Field(default=256, description="Feed-forward dimension")
    VAD_N_MELS: int = Field(default=64, description="Number of mel bins")
    VAD_N_HEADS: int = Field(default=4, description="Number of attention heads")
    VAD_N_LAYERS: int = Field(default=4, description="Number of conformer layers")
    VAD_KERNEL_SIZE: int = Field(default=31, description="Convolution kernel size")
    VAD_DROPOUT: float = Field(default=0.2, description="Dropout rate")
    VAD_NB_FEATURES: int = Field(default=64, description="Performer random features")

    # Detection threshold
    VAD_THRESHOLD: float = Field(
        default=0.5,
        description="Confidence threshold to mark a frame as speech (0.0-1.0)"
    )

    # Smoothing parameters (to prevent choppy audio)
    VAD_MIN_SPEECH_DURATION_MS: int = Field(
        default=250,
        description="Ignore speech bursts shorter than this (removes clicks/pops)"
    )
    VAD_MIN_SILENCE_DURATION_MS: int = Field(
        default=100,
        description="If silence is shorter than this, merge neighboring speech segments"
    )
    VAD_SPEECH_PAD_MS: int = Field(
        default=30,
        description="Add this much padding to start/end of each segment (prevents clipping)"
    )

    # Audio processing
    VAD_SAMPLE_RATE: int = Field(default=16000, description="Target sample rate")
    VAD_N_FFT: int = Field(default=512, description="FFT size for mel spectrogram")
    VAD_HOP_LENGTH: int = Field(default=160, description="Hop length (10ms at 16kHz)")
    VAD_WIN_LENGTH: int = Field(default=400, description="Window length")
    VAD_F_MIN: float = Field(default=20.0, description="Minimum frequency for mel")
    VAD_F_MAX: float = Field(default=7600.0, description="Maximum frequency for mel")

    # Server configuration
    VAD_HOST: str = Field(default="0.0.0.0", description="Server host")
    VAD_PORT: int = Field(default=8000, description="Server port")
    VAD_TEMP_DIR: str = Field(default="temp", description="Temporary directory for audio chunks")

    # WebSocket streaming
    VAD_STREAM_CHUNK_SAMPLES: int = Field(
        default=4000,
        description="Number of samples per streaming chunk (250ms at 16kHz)"
    )
    VAD_STREAM_BUFFER_SECONDS: float = Field(
        default=2.0,
        description="Rolling buffer size for streaming in seconds"
    )


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Convenience function to get settings
settings = get_settings()
