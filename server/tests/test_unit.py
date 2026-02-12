"""
Unit tests for VAD server components.
Tests individual modules in isolation.
"""

import pytest
import torch
import numpy as np
from io import BytesIO
from unittest.mock import patch, MagicMock

# Import modules under test
from app.config import Settings
from app.schemas import SpeechSegment, DetectionResponse, SmoothingConfig
from app.model import (
    VADConformerPerformer,
    ConformerConvModule,
    FeedForward,
    Swish,
)


class TestSettings:
    """Test configuration settings."""
    
    def test_default_values(self):
        """Test that default settings are loaded correctly."""
        settings = Settings()
        assert settings.VAD_SAMPLE_RATE == 16000
        assert settings.VAD_N_MELS == 64
        assert 0.0 <= settings.VAD_THRESHOLD <= 1.0
        
    def test_device_auto(self):
        """Test auto device detection."""
        settings = Settings(VAD_DEVICE="auto")
        assert settings.VAD_DEVICE == "auto"
        
    def test_device_cpu(self):
        """Test CPU device setting."""
        settings = Settings(VAD_DEVICE="cpu")
        assert settings.VAD_DEVICE == "cpu"


class TestSchemas:
    """Test Pydantic schemas."""
    
    def test_speech_segment_creation(self):
        """Test SpeechSegment model creation."""
        segment = SpeechSegment(start=1.0, end=2.5)
        assert segment.start == 1.0
        assert segment.end == 2.5
        
    def test_smoothing_config_defaults(self):
        """Test SmoothingConfig with defaults."""
        config = SmoothingConfig()
        assert config.threshold is None  # Uses global default
        
    def test_smoothing_config_override(self):
        """Test SmoothingConfig with custom values."""
        config = SmoothingConfig(
            threshold=0.7,
            min_speech_duration_ms=300,
        )
        assert config.threshold == 0.7
        assert config.min_speech_duration_ms == 300


class TestModelArchitecture:
    """Test model architecture components."""
    
    def test_swish_activation(self):
        """Test Swish activation function."""
        swish = Swish()
        x = torch.randn(2, 10)
        out = swish(x)
        assert out.shape == x.shape
        
    def test_feed_forward(self):
        """Test FeedForward module."""
        ff = FeedForward(d_model=64, d_ff=128, dropout=0.1)
        x = torch.randn(2, 10, 64)
        out = ff(x)
        assert out.shape == x.shape
        
    def test_conformer_conv_module(self):
        """Test ConformerConvModule."""
        conv = ConformerConvModule(d_model=64, kernel_size=31)
        x = torch.randn(2, 10, 64)
        out = conv(x)
        assert out.shape == x.shape
        
    def test_vad_model_forward(self):
        """Test VADConformerPerformer forward pass."""
        model = VADConformerPerformer(
            n_mels=64,
            d_model=32,  # Small for testing
            n_heads=2,
            d_ff=64,
            n_layers=2,
            kernel_size=15,
        )
        model.eval()
        
        batch_size = 2
        seq_len = 50
        feats = torch.randn(batch_size, seq_len, 64)
        mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
        
        with torch.no_grad():
            logits = model(feats, mask)
        
        assert logits.shape == (batch_size, seq_len)
        
    def test_vad_model_output_range(self):
        """Test that model outputs reasonable logits."""
        model = VADConformerPerformer(
            n_mels=64,
            d_model=32,
            n_heads=2,
            d_ff=64,
            n_layers=2,
        )
        model.eval()
        
        feats = torch.randn(1, 20, 64)
        mask = torch.ones(1, 20, dtype=torch.bool)
        
        with torch.no_grad():
            logits = model(feats, mask)
            probs = torch.sigmoid(logits)
        
        # Probabilities should be in [0, 1]
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0


class TestProcessorUnit:
    """Unit tests for processor logic (without loading actual model)."""
    
    def test_mask_to_segments_simple(self):
        """Test binary mask to segments conversion."""
        from app.processor import VADProcessor
        
        processor = VADProcessor()
        
        # Simple mask: speech from frame 10-30
        mask = np.zeros(100, dtype=np.int32)
        mask[10:30] = 1
        
        segments = processor._mask_to_segments(mask, duration=1.0)
        
        assert len(segments) == 1
        assert segments[0].start > 0
        assert segments[0].end > segments[0].start
        
    def test_remove_short_speech(self):
        """Test filtering short speech bursts."""
        from app.processor import VADProcessor
        
        processor = VADProcessor()
        
        # Mask with short speech burst (3 frames)
        mask = np.zeros(100, dtype=np.int32)
        mask[10:13] = 1  # Too short
        mask[50:70] = 1  # Long enough
        
        filtered = processor._remove_short_sequences(mask, 1, min_length=5)
        
        # Short burst should be removed
        assert filtered[10:13].sum() == 0
        # Long segment should remain
        assert filtered[50:70].sum() == 20
        
    def test_fill_short_silence(self):
        """Test filling short silence gaps."""
        from app.processor import VADProcessor
        
        processor = VADProcessor()
        
        # Mask with short silence gap (3 frames)
        mask = np.ones(100, dtype=np.int32)
        mask[0:10] = 0  # Silence at start
        mask[50:53] = 0  # Short silence gap (should be filled)
        mask[80:100] = 0  # Silence at end
        
        filled = processor._remove_short_sequences(mask, 0, min_length=5)
        
        # Short gap should be filled
        assert filled[50:53].sum() == 3
        # Long silences should remain
        assert filled[0:10].sum() == 0
        assert filled[80:100].sum() == 0
        
    def test_expand_segments(self):
        """Test segment expansion with padding."""
        from app.processor import VADProcessor
        
        processor = VADProcessor()
        
        mask = np.zeros(100, dtype=np.int32)
        mask[30:40] = 1
        
        expanded = processor._expand_segments(mask, pad_frames=5, max_length=100)
        
        # Should be expanded by 5 on each side
        assert expanded[25:45].sum() == 20
        assert expanded[24] == 0
        assert expanded[45] == 0


class TestAudioProcessorUnit:
    """Unit tests for audio processor (mocked torchaudio)."""
    
    @patch('app.processor.torchaudio')
    def test_get_duration(self, mock_torchaudio):
        """Test duration calculation."""
        from app.processor import AudioProcessor
        
        processor = AudioProcessor()
        waveform = torch.randn(1, 16000)  # 1 second at 16kHz
        
        duration = processor.get_duration(waveform, 16000)
        assert duration == 1.0
        
    def test_extract_features_shape(self):
        """Test that feature extraction produces correct shape."""
        from app.processor import AudioProcessor
        
        processor = AudioProcessor()
        
        # 1 second of audio at 16kHz
        waveform = torch.randn(1, 16000)
        features = processor.extract_features(waveform)
        
        # With hop_length=160, we expect ~100 frames per second
        # Shape should be [T, n_mels]
        assert features.dim() == 2
        assert features.shape[1] == 64  # n_mels
        assert features.shape[0] > 0  # Has some frames
