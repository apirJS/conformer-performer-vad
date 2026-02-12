"""
Audio preprocessing and speech segmentation logic.
Handles mel spectrogram extraction and VAD segment detection with smoothing.
"""

import torch
import torchaudio
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from io import BytesIO
import logging

from app.config import settings
from app.model import get_model, get_device
from app.schemas import SpeechSegment

logger = logging.getLogger(__name__)


class AudioProcessor:
    """
    Handles audio preprocessing for VAD inference.
    Extracts mel spectrogram features matching the training pipeline.
    """
    
    def __init__(self):
        self.sample_rate = settings.VAD_SAMPLE_RATE
        self.n_mels = settings.VAD_N_MELS
        self.n_fft = settings.VAD_N_FFT
        self.hop_length = settings.VAD_HOP_LENGTH
        self.win_length = settings.VAD_WIN_LENGTH
        self.f_min = settings.VAD_F_MIN
        self.f_max = settings.VAD_F_MAX
        
        # Create mel spectrogram transform
        self._mel_spec = None
        self._amp_to_db = None
    
    @property
    def mel_spec_transform(self):
        """Lazy initialization of mel spectrogram transform."""
        if self._mel_spec is None:
            self._mel_spec = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=self.n_fft,
                win_length=self.win_length,
                hop_length=self.hop_length,
                n_mels=self.n_mels,
                power=2.0,
                f_min=self.f_min,
                f_max=self.f_max,
            )
        return self._mel_spec
    
    @property
    def amp_to_db_transform(self):
        """Lazy initialization of amplitude to dB transform."""
        if self._amp_to_db is None:
            self._amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power")
        return self._amp_to_db
    
    def load_audio(
        self, 
        audio_path: Union[str, Path, BytesIO],
        target_sr: Optional[int] = None,
    ) -> Tuple[torch.Tensor, int]:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file or BytesIO buffer
            target_sr: Target sample rate (uses settings default if None)
            
        Returns:
            waveform: Audio tensor [1, samples]
            sample_rate: Sample rate of returned audio
        """
        if target_sr is None:
            target_sr = self.sample_rate
        
        waveform = None
        sr = None
        
        # Try torchaudio first
        try:
            if isinstance(audio_path, BytesIO):
                audio_path.seek(0)
                waveform, sr = torchaudio.load(audio_path)
            else:
                waveform, sr = torchaudio.load(str(audio_path))
        except Exception as e:
            logger.warning(f"torchaudio failed: {e}, trying pydub fallback")
            # Fallback to pydub for various audio formats (requires ffmpeg)
            try:
                from pydub import AudioSegment
                
                if isinstance(audio_path, BytesIO):
                    audio_path.seek(0)
                    # Try to detect format from first bytes
                    header = audio_path.read(4)
                    audio_path.seek(0)
                    
                    if header.startswith(b'OggS'):
                        audio = AudioSegment.from_ogg(audio_path)
                    elif header.startswith(b'fLaC'):
                        audio = AudioSegment.from_file(audio_path, format='flac')
                    elif header.startswith(b'ID3') or header[:2] == b'\xff\xfb':
                        audio = AudioSegment.from_mp3(audio_path)
                    elif header.startswith(b'RIFF'):
                        audio = AudioSegment.from_wav(audio_path)
                    else:
                        # Try auto-detect
                        audio = AudioSegment.from_file(audio_path)
                else:
                    audio = AudioSegment.from_file(str(audio_path))
                
                # Convert to numpy array
                sr = audio.frame_rate
                samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
                
                # Normalize based on sample width
                if audio.sample_width == 2:  # 16-bit
                    samples = samples / 32768.0
                elif audio.sample_width == 4:  # 32-bit
                    samples = samples / 2147483648.0
                
                # Handle stereo
                if audio.channels == 2:
                    samples = samples.reshape((-1, 2)).mean(axis=1)
                
                waveform = torch.from_numpy(samples).unsqueeze(0)
                
            except Exception as pydub_error:
                logger.error(f"pydub fallback also failed: {pydub_error}")
                # Last resort: scipy for WAV only
                import scipy.io.wavfile as wavfile
                
                if isinstance(audio_path, BytesIO):
                    audio_path.seek(0)
                    sr, audio_data = wavfile.read(audio_path)
                else:
                    sr, audio_data = wavfile.read(str(audio_path))
                
                # Convert to float tensor
                if audio_data.dtype == np.int16:
                    audio_data = audio_data.astype(np.float32) / 32768.0
                elif audio_data.dtype == np.int32:
                    audio_data = audio_data.astype(np.float32) / 2147483648.0
                elif audio_data.dtype == np.float32:
                    pass
                else:
                    audio_data = audio_data.astype(np.float32)
                
                # Handle stereo/mono
                if audio_data.ndim == 1:
                    waveform = torch.from_numpy(audio_data).unsqueeze(0)
                else:
                    # [samples, channels] -> [channels, samples]
                    waveform = torch.from_numpy(audio_data.T)
        
        # Resample if necessary
        if sr != target_sr:
            waveform = torchaudio.functional.resample(waveform, sr, target_sr)
            sr = target_sr
        
        # Convert to mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        return waveform, sr
    
    def extract_features(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract mel spectrogram features from waveform.
        
        Args:
            waveform: Audio tensor [1, samples] or [samples]
            
        Returns:
            features: Normalized mel features [T, n_mels]
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        # Extract mel spectrogram
        mel_spec = self.mel_spec_transform(waveform)  # [1, n_mels, T]
        
        # Convert to dB scale
        mel_db = self.amp_to_db_transform(mel_spec + 1e-12)
        mel_db = mel_db.squeeze(0)  # [n_mels, T]
        
        # Per-utterance Z-normalization (critical: matches training)
        mel_normalized = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
        
        # Transpose to [T, n_mels]
        return mel_normalized.t()
    
    def extract_features_raw(self, waveform: torch.Tensor) -> torch.Tensor:
        """
        Extract mel spectrogram features WITHOUT normalization.
        Used for streaming where normalization is applied at inference time.
        
        Args:
            waveform: Audio tensor [1, samples] or [samples]
            
        Returns:
            features: Unnormalized mel-dB features [T, n_mels]
        """
        if waveform.dim() == 1:
            waveform = waveform.unsqueeze(0)
        
        # Extract mel spectrogram
        mel_spec = self.mel_spec_transform(waveform)  # [1, n_mels, T]
        
        # Convert to dB scale (no normalization)
        mel_db = self.amp_to_db_transform(mel_spec + 1e-12)
        mel_db = mel_db.squeeze(0)  # [n_mels, T]
        
        # Transpose to [T, n_mels] but don't normalize
        return mel_db.t()
    
    def get_duration(self, waveform: torch.Tensor, sample_rate: int) -> float:
        """Get duration of audio in seconds."""
        return waveform.shape[-1] / sample_rate


class VADProcessor:
    """
    Voice Activity Detection processor.
    Handles inference and segment detection with smoothing.
    """
    
    def __init__(self):
        self.audio_processor = AudioProcessor()
        self.frame_rate = settings.VAD_SAMPLE_RATE / settings.VAD_HOP_LENGTH  # 100 fps
        self.frame_duration_ms = 1000.0 / self.frame_rate  # 10ms per frame
    
    @torch.no_grad()
    def get_frame_probabilities(
        self, 
        audio_path: Union[str, Path, BytesIO],
        chunk_seconds: float = 4.0,
        overlap_ratio: float = 0.5,
    ) -> Tuple[np.ndarray, float]:
        """
        Run inference on audio file to get per-frame speech probabilities.
        Uses sliding window with overlap for long audio files.
        
        Args:
            audio_path: Path to audio file
            chunk_seconds: Max chunk size in seconds (default: 4.0)
            overlap_ratio: Overlap between chunks (default: 0.5 = 50%)
            
        Returns:
            probabilities: Per-frame speech probabilities [T]
            duration: Audio duration in seconds
        """
        # Load and preprocess audio
        waveform, sr = self.audio_processor.load_audio(audio_path)
        duration = self.audio_processor.get_duration(waveform, sr)
        
        # Extract features
        features = self.audio_processor.extract_features(waveform)  # [T, n_mels]
        total_frames = features.shape[0]
        
        # Prepare for model
        device = get_device()
        model = get_model()
        
        # Calculate chunk size in frames (100 fps)
        chunk_frames = int(chunk_seconds * self.frame_rate)  # 400 frames for 4s
        hop_frames = int(chunk_frames * (1 - overlap_ratio))  # 200 frames for 50% overlap
        
        # If audio is short enough, process in one go
        if total_frames <= chunk_frames:
            feats = features.unsqueeze(0).to(device)  # [1, T, n_mels]
            mask = torch.ones(1, feats.shape[1], dtype=torch.bool, device=device)
            
            # Use autocast for mixed precision on GPU
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(feats, mask)  # [1, T]
            
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()  # [T]
            return probs, duration
        
        # Sliding window inference for long audio
        all_probs = np.zeros(total_frames, dtype=np.float32)
        all_counts = np.zeros(total_frames, dtype=np.float32)  # For averaging overlaps
        
        num_chunks = (total_frames - chunk_frames) // hop_frames + 2
        
        for i in range(num_chunks):
            start_frame = i * hop_frames
            end_frame = min(start_frame + chunk_frames, total_frames)
            
            if start_frame >= total_frames:
                break
            
            # Extract chunk features
            chunk_features = features[start_frame:end_frame]  # [chunk_len, n_mels]
            
            # Add batch dimension
            feats = chunk_features.unsqueeze(0).to(device)  # [1, chunk_len, n_mels]
            mask = torch.ones(1, feats.shape[1], dtype=torch.bool, device=device)
            
            # Run inference with autocast for mixed precision on GPU
            with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(feats, mask)  # [1, chunk_len]
            chunk_probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()  # [chunk_len]
            
            # Accumulate with overlap handling
            actual_len = end_frame - start_frame
            all_probs[start_frame:end_frame] += chunk_probs[:actual_len]
            all_counts[start_frame:end_frame] += 1
        
        # Average overlapping regions
        all_counts = np.maximum(all_counts, 1)  # Avoid division by zero
        probs = all_probs / all_counts
        
        return probs, duration
    
    def segment_audio(
        self,
        probabilities: np.ndarray,
        duration: float,
        threshold: Optional[float] = None,
        min_speech_duration_ms: Optional[int] = None,
        min_silence_duration_ms: Optional[int] = None,
        speech_pad_ms: Optional[int] = None,
    ) -> List[SpeechSegment]:
        """
        Convert frame probabilities to speech segments with smoothing.
        
        Segmentation Algorithm:
        1. Apply threshold to create binary mask
        2. Filter out speech sequences shorter than min_speech_duration
        3. Fill in silence gaps shorter than min_silence_duration
        4. Expand segments by speech_pad (clamping to file duration)
        
        Args:
            probabilities: Per-frame speech probabilities [T]
            duration: Total audio duration in seconds
            threshold: Confidence threshold (uses settings default if None)
            min_speech_duration_ms: Minimum speech duration (uses settings default if None)
            min_silence_duration_ms: Minimum silence duration (uses settings default if None)
            speech_pad_ms: Padding to add to segments (uses settings default if None)
            
        Returns:
            List of SpeechSegment objects
        """
        # Use defaults from settings if not provided
        if threshold is None:
            threshold = settings.VAD_THRESHOLD
        if min_speech_duration_ms is None:
            min_speech_duration_ms = settings.VAD_MIN_SPEECH_DURATION_MS
        if min_silence_duration_ms is None:
            min_silence_duration_ms = settings.VAD_MIN_SILENCE_DURATION_MS
        if speech_pad_ms is None:
            speech_pad_ms = settings.VAD_SPEECH_PAD_MS
        
        # Convert ms to frames
        min_speech_frames = int(min_speech_duration_ms / self.frame_duration_ms)
        min_silence_frames = int(min_silence_duration_ms / self.frame_duration_ms)
        pad_frames = int(speech_pad_ms / self.frame_duration_ms)
        
        # Step 1: Apply threshold to create binary mask
        binary_mask = (probabilities >= threshold).astype(np.int32)
        
        # Step 2: Filter out short speech bursts
        binary_mask = self._remove_short_sequences(binary_mask, 1, min_speech_frames)
        
        # Step 3: Fill in short silence gaps
        binary_mask = self._remove_short_sequences(binary_mask, 0, min_silence_frames)
        
        # Step 4: Expand segments by padding
        binary_mask = self._expand_segments(binary_mask, pad_frames, len(probabilities))
        
        # Convert binary mask to segments (pass original probabilities for averaging)
        segments = self._mask_to_segments(binary_mask, duration, probabilities)
        
        return segments
    
    def _remove_short_sequences(
        self, 
        mask: np.ndarray, 
        target_value: int, 
        min_length: int
    ) -> np.ndarray:
        """Remove sequences of target_value shorter than min_length."""
        if min_length <= 0:
            return mask
        
        result = mask.copy()
        seq_start = None
        
        for i in range(len(mask)):
            if mask[i] == target_value:
                if seq_start is None:
                    seq_start = i
            else:
                if seq_start is not None:
                    seq_length = i - seq_start
                    if seq_length < min_length:
                        # Remove this short sequence
                        result[seq_start:i] = 1 - target_value
                    seq_start = None
        
        # Handle sequence at end
        if seq_start is not None:
            seq_length = len(mask) - seq_start
            if seq_length < min_length:
                result[seq_start:] = 1 - target_value
        
        return result
    
    def _expand_segments(
        self, 
        mask: np.ndarray, 
        pad_frames: int, 
        max_length: int
    ) -> np.ndarray:
        """Expand speech segments by pad_frames on each side."""
        if pad_frames <= 0:
            return mask
        
        result = mask.copy()
        
        # Find speech segment boundaries
        in_speech = False
        segments = []
        start = 0
        
        for i in range(len(mask)):
            if mask[i] == 1 and not in_speech:
                start = i
                in_speech = True
            elif mask[i] == 0 and in_speech:
                segments.append((start, i))
                in_speech = False
        
        if in_speech:
            segments.append((start, len(mask)))
        
        # Expand each segment
        for start, end in segments:
            new_start = max(0, start - pad_frames)
            new_end = min(max_length, end + pad_frames)
            result[new_start:new_end] = 1
        
        return result
    
    def _mask_to_segments(
        self, 
        mask: np.ndarray, 
        duration: float,
        probabilities: Optional[np.ndarray] = None
    ) -> List[SpeechSegment]:
        """Convert binary mask to list of SpeechSegment objects."""
        segments = []
        in_speech = False
        start_time = 0.0
        start_frame = 0
        
        for i in range(len(mask)):
            frame_time = i * self.frame_duration_ms / 1000.0
            
            if mask[i] == 1 and not in_speech:
                start_time = frame_time
                start_frame = i
                in_speech = True
            elif mask[i] == 0 and in_speech:
                end_time = frame_time
                # Calculate average probability for this segment
                avg_prob = None
                if probabilities is not None:
                    avg_prob = round(float(np.mean(probabilities[start_frame:i])), 4)
                segments.append(SpeechSegment(
                    start=round(start_time, 3),
                    end=round(end_time, 3),
                    probability=avg_prob
                ))
                in_speech = False
        
        # Handle segment at end
        if in_speech:
            end_time = min(len(mask) * self.frame_duration_ms / 1000.0, duration)
            avg_prob = None
            if probabilities is not None:
                avg_prob = round(float(np.mean(probabilities[start_frame:])), 4)
            segments.append(SpeechSegment(
                start=round(start_time, 3),
                end=round(end_time, 3),
                probability=avg_prob
            ))
        
        return segments
    
    def process_audio(
        self,
        audio_path: Union[str, Path, BytesIO],
        threshold: Optional[float] = None,
        min_speech_duration_ms: Optional[int] = None,
        min_silence_duration_ms: Optional[int] = None,
        speech_pad_ms: Optional[int] = None,
    ) -> Tuple[List[SpeechSegment], float, float]:
        """
        Complete VAD processing pipeline.
        
        Args:
            audio_path: Path to audio file
            threshold: Confidence threshold
            min_speech_duration_ms: Minimum speech duration
            min_silence_duration_ms: Minimum silence duration
            speech_pad_ms: Padding for segments
            
        Returns:
            segments: List of detected speech segments
            duration: Total audio duration
            speech_ratio: Ratio of speech to total duration
        """
        # Get frame probabilities
        probs, duration = self.get_frame_probabilities(audio_path)
        
        # Segment audio
        segments = self.segment_audio(
            probs,
            duration,
            threshold=threshold,
            min_speech_duration_ms=min_speech_duration_ms,
            min_silence_duration_ms=min_silence_duration_ms,
            speech_pad_ms=speech_pad_ms,
        )
        
        # Calculate speech ratio
        speech_duration = sum(seg.end - seg.start for seg in segments)
        speech_ratio = speech_duration / duration if duration > 0 else 0.0
        
        return segments, duration, speech_ratio


class StreamProcessor:
    """
    Streaming VAD processor for real-time processing.
    Uses incremental feature extraction with EMA normalization and temporal smoothing.
    """
    
    def __init__(self):
        self.audio_processor = AudioProcessor()
        self.sample_rate = settings.VAD_SAMPLE_RATE
        self.hop_length = settings.VAD_HOP_LENGTH
        
        # Context window for inference (50 frames = 0.5s for responsiveness)
        self.context_frames = 50
        
        # Rolling feature buffer (stores mel features, not raw audio)
        self._feature_buffer: Optional[torch.Tensor] = None
        self._max_feature_frames = 200  # ~2s of features
        
        # Audio accumulator for partial chunks
        self._audio_accumulator = torch.zeros(1, 0)
        self._min_samples_for_feature = self.hop_length * 2
        
        # Running normalization stats (EMA)
        self._running_mean: Optional[float] = None
        self._running_std: Optional[float] = None
        self._ema_alpha = 0.1  # How fast to adapt (lower = more stable)
        
        # Temporal smoothing
        self._prob_ema = 0.0  # Smoothed probability
        self._prob_ema_alpha = 0.3  # Smoothing factor for probability
        self._is_speech_state = False  # Current speech state
        self._speech_on_threshold = 0.4  # Threshold to turn ON speech
        self._speech_off_threshold = 0.25  # Threshold to turn OFF speech (hysteresis)
        
        # Use the configured threshold for reference
        self.threshold = settings.VAD_THRESHOLD
        
        # Device caching
        self._device = None
        self._model = None
    
    def reset(self):
        """Reset all buffers and state."""
        self._feature_buffer = None
        self._audio_accumulator = torch.zeros(1, 0)
        self._running_mean = None
        self._running_std = None
        self._prob_ema = 0.0
        self._is_speech_state = False
    
    def update_config(
        self,
        threshold: Optional[float] = None,
        min_speech_duration_ms: Optional[int] = None,
        min_silence_duration_ms: Optional[int] = None,
        speech_pad_ms: Optional[int] = None,
    ):
        """Update processing configuration."""
        if threshold is not None:
            self.threshold = threshold
            # Adjust hysteresis thresholds based on configured threshold
            self._speech_on_threshold = threshold * 0.8
            self._speech_off_threshold = threshold * 0.5
    
    def _ensure_model_cached(self):
        """Cache model and device references for faster access."""
        if self._model is None:
            self._device = get_device()
            self._model = get_model()
    
    def _extract_incremental_features(self, audio_chunk: torch.Tensor) -> Optional[torch.Tensor]:
        """
        Extract mel features from new audio chunk only (UNNORMALIZED).
        """
        # Accumulate audio
        self._audio_accumulator = torch.cat([self._audio_accumulator, audio_chunk], dim=1)
        
        if self._audio_accumulator.shape[1] < self._min_samples_for_feature:
            return None
        
        # Extract RAW features
        new_features = self.audio_processor.extract_features_raw(self._audio_accumulator)
        
        # Keep overlap for continuity
        keep_samples = self.hop_length
        if self._audio_accumulator.shape[1] > keep_samples:
            self._audio_accumulator = self._audio_accumulator[:, -keep_samples:]
        
        return new_features
    
    def _update_running_stats(self, features: torch.Tensor):
        """Update running mean/std using EMA."""
        batch_mean = float(features.mean())
        batch_std = float(features.std())
        
        if self._running_mean is None:
            self._running_mean = batch_mean
            self._running_std = batch_std
        else:
            self._running_mean = (1 - self._ema_alpha) * self._running_mean + self._ema_alpha * batch_mean
            self._running_std = (1 - self._ema_alpha) * self._running_std + self._ema_alpha * batch_std
    
    def _normalize_features(self, features: torch.Tensor) -> torch.Tensor:
        """Normalize using running EMA statistics."""
        if self._running_mean is None:
            # First time - use batch stats
            mean = features.mean()
            std = features.std() + 1e-6
        else:
            mean = self._running_mean
            std = max(self._running_std, 1e-6)
        
        return (features - mean) / std
    
    def _update_feature_buffer(self, new_features: torch.Tensor):
        """Add new features to rolling buffer."""
        if self._feature_buffer is None:
            self._feature_buffer = new_features
        else:
            self._feature_buffer = torch.cat([self._feature_buffer, new_features], dim=0)
        
        if self._feature_buffer.shape[0] > self._max_feature_frames:
            self._feature_buffer = self._feature_buffer[-self._max_feature_frames:]
    
    def add_audio(self, audio_chunk: torch.Tensor) -> Dict:
        """
        Add audio chunk and run inference incrementally.
        Uses EMA normalization and temporal smoothing with hysteresis.
        """
        if audio_chunk.dim() == 1:
            audio_chunk = audio_chunk.unsqueeze(0)
        
        # Extract features from new chunk only
        new_features = self._extract_incremental_features(audio_chunk)
        
        if new_features is None:
            return {
                "is_speech": self._is_speech_state,
                "probability": self._prob_ema,
                "buffer_duration": self._audio_accumulator.shape[1] / self.sample_rate,
            }
        
        # Update feature buffer and running normalization stats
        self._update_feature_buffer(new_features)
        self._update_running_stats(new_features)
        
        # Get context window for inference
        context = self._feature_buffer[-self.context_frames:]
        
        # Normalize using running EMA statistics
        context = self._normalize_features(context)
        
        # Run inference
        self._ensure_model_cached()
        
        feats = context.unsqueeze(0).to(self._device)
        mask = torch.ones(1, feats.shape[1], dtype=torch.bool, device=self._device)
        
        with torch.inference_mode():
            with torch.autocast(device_type=self._device.type, enabled=(self._device.type == "cuda")):
                logits = self._model(feats, mask)
            probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()
        
        # Get raw probability
        raw_prob = float(probs[-1]) if len(probs) > 0 else 0.0
        
        # Apply probability smoothing (EMA)
        self._prob_ema = (1 - self._prob_ema_alpha) * self._prob_ema + self._prob_ema_alpha * raw_prob
        
        # Apply hysteresis for speech detection
        if self._is_speech_state:
            # Currently in speech, need to go below off_threshold to switch to silence
            if self._prob_ema < self._speech_off_threshold:
                self._is_speech_state = False
        else:
            # Currently in silence, need to go above on_threshold to switch to speech
            if self._prob_ema >= self._speech_on_threshold:
                self._is_speech_state = True
        
        # Debug logging
        import logging
        logger = logging.getLogger(__name__)
        if self._prob_ema > 0.2:
            logger.info(f"Stream VAD: raw={raw_prob:.3f}, smooth={self._prob_ema:.3f}, is_speech={self._is_speech_state}")
        
        return {
            "is_speech": self._is_speech_state,
            "probability": self._prob_ema,
            "buffer_duration": self._feature_buffer.shape[0] * self.hop_length / self.sample_rate,
        }



# Global processor instances
_vad_processor: Optional[VADProcessor] = None


def get_processor() -> VADProcessor:
    """Get the VAD processor instance."""
    global _vad_processor
    if _vad_processor is None:
        _vad_processor = VADProcessor()
    return _vad_processor
