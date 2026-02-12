"""
Integration tests for VAD server API.
Tests the full application stack with real model loading.
"""

import pytest
import torch
import torchaudio
import numpy as np
from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from unittest.mock import patch
import os

# Set test environment
os.environ["VAD_MODEL_PATH"] = str(Path(__file__).parent.parent / "best_model.pth")
os.environ["VAD_DEVICE"] = "cpu"

from app.main import app
from app.model import load_model, get_device, is_model_loaded
from app.processor import VADProcessor, get_processor


@pytest.fixture(scope="module")
def client():
    """Create test client with lifespan handling."""
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module") 
def sample_audio():
    """Generate a sample audio file for testing."""
    import scipy.io.wavfile as wavfile
    
    # Create 2 seconds of audio with speech-like features
    sr = 16000
    duration = 2.0
    samples = int(sr * duration)
    
    # Create a more speech-like signal (not just noise/tone)
    t = np.linspace(0, duration, samples)
    
    # Mix of frequencies typical of speech (100-4000 Hz)
    signal = np.zeros(samples)
    for freq in [200, 400, 800, 1200, 2000]:
        signal += 0.2 * np.sin(2 * np.pi * freq * t)
    
    # Add some noise
    signal += 0.05 * np.random.randn(samples)
    
    # Normalize
    signal = signal / np.abs(signal).max()
    
    # Convert to 16-bit PCM
    signal_int16 = (signal * 32767).astype(np.int16)
    
    # Save to buffer
    buffer = BytesIO()
    wavfile.write(buffer, sr, signal_int16)
    buffer.seek(0)
    
    return buffer.getvalue(), duration


@pytest.fixture(scope="module")
def silence_audio():
    """Generate a silent audio file for testing."""
    import scipy.io.wavfile as wavfile
    
    sr = 16000
    duration = 1.0
    samples = int(sr * duration)
    
    # Very quiet noise (should be detected as silence)
    signal = 0.001 * np.random.randn(samples)
    signal_int16 = (signal * 32767).astype(np.int16)
    
    buffer = BytesIO()
    wavfile.write(buffer, sr, signal_int16)
    buffer.seek(0)
    
    return buffer.getvalue(), duration


class TestHealthEndpoint:
    """Test health check endpoints."""
    
    def test_health_check(self, client):
        """Test GET / endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        
    def test_health_alias(self, client):
        """Test GET /health endpoint."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert "status" in data


class TestConfigEndpoint:
    """Test configuration endpoint."""
    
    def test_get_config(self, client):
        """Test GET /config endpoint."""
        response = client.get("/config")
        assert response.status_code == 200
        data = response.json()
        assert "threshold" in data
        assert "sample_rate" in data
        assert data["sample_rate"] == 16000


class TestDetectEndpoint:
    """Test speech detection endpoint."""
    
    def test_detect_single_file(self, client, sample_audio):
        """Test POST /detect with single file."""
        audio_bytes, duration = sample_audio
        
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        response = client.post("/detect", files=files, params={"save_chunks": False})
        
        assert response.status_code == 200
        data = response.json()
        
        assert "task_id" in data
        assert "results" in data
        assert len(data["results"]) == 1
        
        result = data["results"][0]
        assert result["filename"] == "test.wav"
        assert result["duration"] > 0
        assert "segments" in result
        assert "speech_ratio" in result
        
    def test_detect_multiple_files(self, client, sample_audio, silence_audio):
        """Test POST /detect with multiple files."""
        audio1, _ = sample_audio
        audio2, _ = silence_audio
        
        files = [
            ("files", ("speech.wav", audio1, "audio/wav")),
            ("files", ("silence.wav", audio2, "audio/wav")),
        ]
        response = client.post("/detect", files=files, params={"save_chunks": False})
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 2
        
    def test_detect_with_threshold_override(self, client, sample_audio):
        """Test POST /detect with custom threshold."""
        audio_bytes, _ = sample_audio
        
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        
        # Test with very high threshold (should detect less speech)
        response = client.post(
            "/detect",
            files=files,
            params={"threshold": 0.99, "save_chunks": False}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["config"]["threshold"] == 0.99
        
    def test_detect_with_smoothing_params(self, client, sample_audio):
        """Test POST /detect with custom smoothing parameters."""
        audio_bytes, _ = sample_audio
        
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        response = client.post(
            "/detect",
            files=files,
            params={
                "min_speech_duration_ms": 500,
                "min_silence_duration_ms": 200,
                "speech_pad_ms": 50,
                "save_chunks": False,
            }
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["config"]["min_speech_duration_ms"] == 500
        assert data["config"]["min_silence_duration_ms"] == 200
        assert data["config"]["speech_pad_ms"] == 50
        
    def test_detect_with_save_chunks(self, client, sample_audio):
        """Test POST /detect with save_chunks=True."""
        audio_bytes, _ = sample_audio
        
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        response = client.post(
            "/detect",
            files=files,
            params={"save_chunks": True}
        )
        
        assert response.status_code == 200
        # Note: chunk_paths may be empty if no speech detected
        

class TestDownloadEndpoints:
    """Test download endpoints."""
    
    def test_download_csv_not_found(self, client):
        """Test GET /download/csv with invalid task_id."""
        response = client.get("/download/csv/invalid-task-id")
        assert response.status_code == 404
        
    def test_download_json_not_found(self, client):
        """Test GET /download/json with invalid task_id."""
        response = client.get("/download/json/invalid-task-id")
        assert response.status_code == 404
        
    def test_download_csv_after_detect(self, client, sample_audio):
        """Test CSV download after detection."""
        audio_bytes, _ = sample_audio
        
        # First run detection
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        detect_response = client.post("/detect", files=files, params={"save_chunks": False})
        task_id = detect_response.json()["task_id"]
        
        # Then download CSV
        csv_response = client.get(f"/download/csv/{task_id}")
        assert csv_response.status_code == 200
        assert "text/csv" in csv_response.headers["content-type"]
        
    def test_download_json_after_detect(self, client, sample_audio):
        """Test JSON download after detection."""
        audio_bytes, _ = sample_audio
        
        files = [("files", ("test.wav", audio_bytes, "audio/wav"))]
        detect_response = client.post("/detect", files=files, params={"save_chunks": False})
        task_id = detect_response.json()["task_id"]
        
        json_response = client.get(f"/download/json/{task_id}")
        assert json_response.status_code == 200
        data = json_response.json()
        assert "results" in data


class TestModelLoading:
    """Test model loading functionality."""
    
    def test_model_is_loaded(self):
        """Test that model loads correctly."""
        assert is_model_loaded() is True
        
    def test_device_is_cpu(self):
        """Test that device is CPU in test environment."""
        device = get_device()
        assert device.type == "cpu"


class TestProcessorIntegration:
    """Test processor with real audio processing."""
    
    def test_process_audio_file(self, sample_audio):
        """Test full audio processing pipeline."""
        audio_bytes, expected_duration = sample_audio
        
        processor = get_processor()
        buffer = BytesIO(audio_bytes)
        
        segments, duration, speech_ratio = processor.process_audio(buffer)
        
        assert abs(duration - expected_duration) < 0.1
        assert 0.0 <= speech_ratio <= 1.0
        assert isinstance(segments, list)
        
    def test_get_frame_probabilities(self, sample_audio):
        """Test frame probability extraction."""
        audio_bytes, _ = sample_audio
        
        processor = get_processor()
        buffer = BytesIO(audio_bytes)
        
        probs, duration = processor.get_frame_probabilities(buffer)
        
        assert len(probs) > 0
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0
        assert duration > 0
