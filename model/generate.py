#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Offline data factory for VAD:
- Reads FLEURS audio+labels and diverse noise/RIR sources
- Generates positive and hard-negative windows (low-SNR-heavy, babble-focused)
- Saves log-Mel features and frame labels as .npy
- Emits train.csv / val.csv / test.csv manifests

GPU: RIR convolution and Mel/dB are executed on CUDA if available.

Audio: 16 kHz mono, 30 ms frame, 10 ms hop
"""
import argparse, os, random, math, csv
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import torchaudio
import torch
import torch.nn.functional as F
from tqdm import tqdm

# -----------------------------
# Audio config
# -----------------------------
SR = 16_000
FRAME_MS = 30.0
HOP_MS = 10.0
N_MELS = 64
WIN_LENGTH = int(SR * FRAME_MS / 1000)
HOP_LENGTH = int(SR * HOP_MS / 1000)
SEGMENT_SEC_DEFAULT = 4.0

# Will be initialized in main() with the chosen device
mel_spec = None
amp_to_db = None
DEVICE = torch.device("cpu")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_wav(
    path: Path, target_len: Optional[int] = None
) -> Tuple[torch.Tensor, Optional[int], bool]:
    """Load audio (CPU), resample to 16 kHz mono, random crop/pad to target_len if provided.
    Returns (wav, crop_start_samples, was_padded) where:
    - crop_start_samples is None if no cropping occurred
    - was_padded indicates if audio was padded (extended)
    """
    wav, sr = torchaudio.load(str(path))
    if sr != SR:
        wav = torchaudio.functional.resample(wav, sr, SR)
    wav = wav.mean(0, keepdim=True)  # mono [1, T]

    crop_start = None
    was_padded = False
    if target_len is not None:
        T = wav.shape[1]
        if T >= target_len:
            crop_start = random.randint(0, T - target_len)
            wav = wav[:, crop_start : crop_start + target_len]
        else:
            wav = F.pad(wav, (0, target_len - T))
            was_padded = True
    return wav, crop_start, was_padded  # CPU tensor, crop position, padding flag


def rir_convolve(x: torch.Tensor, rir_wav: torch.Tensor) -> torch.Tensor:
    """Fast FFT-free RIR via 1D conv, runs on the same device as x."""
    dev = x.device
    rir = rir_wav.to(dev)
    rir = rir / (rir.abs().max() + 1e-8)
    x = F.pad(x, (rir.shape[1] - 1, 0))
    x = x.unsqueeze(0)  # [B=1, C=1, T]
    w = rir.flip(-1).unsqueeze(0).to(dev)  # [1, 1, Tr]
    y = F.conv1d(x, w)
    return y.squeeze(0)  # [1, T]


def mix_at_snr(
    target: torch.Tensor, noise: torch.Tensor, snr_db: float
) -> torch.Tensor:
    """Mix noise into target at desired SNR (runs on target.device)."""
    dev = target.device
    noise = noise.to(dev)
    T = target.shape[1]
    if noise.shape[1] < T:
        reps = math.ceil(T / noise.shape[1])
        noise = noise.repeat(1, reps)[:, :T]
    else:
        start = random.randint(0, noise.shape[1] - T)
        noise = noise[:, start : start + T]
    s = target
    n = noise
    s_pow = (s**2).mean().clamp_min(1e-12)
    n_pow = (n**2).mean().clamp_min(1e-12)
    desired_n_pow = s_pow / (10 ** (snr_db / 10))
    scale = torch.sqrt((desired_n_pow / n_pow))
    return s + scale * n


def spec_augment(
    feat: torch.Tensor,
    max_t: float = 0.05,
    num_t: int = 2,
    max_f: int = 8,
    num_f: int = 2,
):
    """Time/freq masking; device-agnostic (CPU or CUDA)."""
    n_mels, T = feat.shape
    x = feat.clone()
    t_width = int(T * max_t)
    for _ in range(num_t):
        if T <= 1:
            break
        w = random.randint(0, max(0, t_width))
        t0 = random.randint(0, max(0, T - w))
        x[:, t0 : t0 + w] = x.mean()
    for _ in range(num_f):
        w = random.randint(0, max(0, max_f))
        f0 = random.randint(0, max(0, n_mels - w))
        x[f0 : f0 + w, :] = x.mean()
    return x


def to_logmel(wav: torch.Tensor) -> torch.Tensor:
    """Compute log-Mel on DEVICE and return features on DEVICE (normalize per utterance)."""
    assert mel_spec is not None and amp_to_db is not None
    x = wav.to(DEVICE)  # [1, T] on device
    S = mel_spec(x)  # [1, n_mels, T_frames] on device
    S = amp_to_db(S + 1e-12).squeeze(0)  # [n_mels, T_frames]
    S = (S - S.mean()) / (S.std() + 1e-6)
    return S  # stays on DEVICE; caller saves with .cpu().numpy()


def resample_labels_to_frames(y: np.ndarray, T: int) -> np.ndarray:
    if len(y) == T:
        return y.astype(np.uint8)
    x_old = np.linspace(0, 1, len(y), endpoint=False)
    x_new = np.linspace(0, 1, T, endpoint=False)
    y_interp = np.interp(x_new, x_old, y.astype(np.float32))
    return (y_interp >= 0.5).astype(np.uint8)


def crop_labels_to_match(
    labels: np.ndarray, crop_start: int, crop_length: int
) -> np.ndarray:
    """Crop labels to match the audio crop."""
    # Convert audio sample positions to label frame positions
    frame_crop_start = crop_start // HOP_LENGTH
    frame_crop_length = crop_length // HOP_LENGTH

    if frame_crop_start >= len(labels):
        return np.zeros(frame_crop_length, dtype=np.uint8)

    frame_crop_end = min(len(labels), frame_crop_start + frame_crop_length)
    cropped_labels = labels[frame_crop_start:frame_crop_end]

    # Pad if needed
    if len(cropped_labels) < frame_crop_length:
        cropped_labels = np.pad(
            cropped_labels, (0, frame_crop_length - len(cropped_labels))
        )

    return cropped_labels


def pad_labels_to_match(labels: np.ndarray, audio_length: int) -> np.ndarray:
    """Pad labels with zeros to match padded audio length."""
    # Convert audio sample length to expected frame count
    expected_frames = audio_length // HOP_LENGTH

    if len(labels) >= expected_frames:
        return labels[:expected_frames].astype(np.uint8)

    # Pad with zeros (non-speech) for the extended portion
    padded_labels = np.pad(labels, (0, expected_frames - len(labels)))
    return padded_labels.astype(np.uint8)


def rasterize_event_to_frames(
    start_s: float, dur_s: float, T: int, hop_s: float = HOP_MS / 1000.0
) -> np.ndarray:
    frames = np.zeros(T, dtype=np.uint8)
    s0 = int(start_s / hop_s)
    s1 = int((start_s + dur_s) / hop_s)
    s0 = max(0, min(T, s0))
    s1 = max(0, min(T, s1))
    if s1 > s0:
        frames[s0:s1] = 1
    return frames


def simulate_ava_compression(wav: torch.Tensor, p_apply: float = 0.8) -> torch.Tensor:
    """Simulate YouTube/AVASpeech-style compression artifacts.

    Args:
        wav: Input audio tensor [1, T]
        p_apply: Probability of applying each compression component

    Returns:
        Audio with simulated compression artifacts
    """
    if random.random() > p_apply:
        return wav  # Skip augmentation with probability 1-p_apply

    device = wav.device
    x = wav.clone()

    # 1. Dynamic range compression
    if random.random() < p_apply:
        # Compute RMS
        rms = torch.sqrt(torch.mean(x**2) + 1e-8)
        # Compression ratio (YouTube typically uses 2:1 to 4:1)
        ratio = random.uniform(2.0, 4.0)
        threshold = rms * random.uniform(0.5, 0.9)

        # Apply compression: anything above threshold gets reduced by ratio
        x_abs = torch.abs(x)
        mask = x_abs > threshold
        x_over = x_abs[mask] - threshold
        x_comp = threshold + x_over / ratio
        # Maintain sign
        x[mask] = x_comp * torch.sign(x[mask])

        # Apply makeup gain to compensate for reduction
        makeup = random.uniform(1.0, 1.5)
        x = torch.clamp(x * makeup, -1.0, 1.0)

    # 2. High frequency roll-off (YouTube/compressed audio often lacks high frequencies)
    if random.random() < p_apply:
        # Simple low-pass filter using convolution
        cutoff = random.uniform(0.7, 0.95)  # Proportion of frequency spectrum to keep
        filter_len = random.choice([101, 201, 301])
        t = torch.arange(-filter_len // 2, filter_len // 2 + 1, device=device).float()

        # Sinc filter with Hanning window
        fc = cutoff * 0.5  # Normalized cutoff frequency
        h = torch.zeros_like(t)
        zero_idx = t == 0
        h[~zero_idx] = torch.sin(2 * math.pi * fc * t[~zero_idx]) / (
            math.pi * t[~zero_idx]
        )
        h[zero_idx] = 2 * fc

        # Apply Hanning window - PERBAIKAN: gunakan len(t) bukan filter_len
        window_len = len(t)
        n = torch.arange(window_len, device=device).float()
        window = 0.5 - 0.5 * torch.cos(2 * math.pi * n / (window_len - 1))
        h = h * window

        # Normalize
        h = h / h.sum()

        # Apply filter (pad to avoid edge effects)
        x_pad = F.pad(x, (filter_len // 2, filter_len // 2))
        x = F.conv1d(x_pad.unsqueeze(0), h.view(1, 1, -1), padding=0).squeeze(0)

    # 3. Add codec quantization noise
    if random.random() < p_apply:
        noise_level = random.uniform(0.0001, 0.001)
        # Codec noise is usually correlated and stronger in higher frequencies
        noise = torch.randn_like(x) * noise_level
        # Apply simple spectral shaping for more realistic noise
        noise_filter_len = 31
        t = torch.arange(
            -noise_filter_len // 2, noise_filter_len // 2 + 1, device=device
        ).float()
        h = torch.exp(-(t**2) / (2 * (noise_filter_len // 4) ** 2))
        h = h / h.sum()
        noise_pad = F.pad(noise, (noise_filter_len // 2, noise_filter_len // 2))
        shaped_noise = F.conv1d(
            noise_pad.unsqueeze(0), h.view(1, 1, -1), padding=0
        ).squeeze(0)
        
        # PERBAIKAN: Pastikan ukuran shaped_noise sama dengan x
        if shaped_noise.shape[1] != x.shape[1]:
            if shaped_noise.shape[1] > x.shape[1]:
                # Potong jika terlalu panjang
                shaped_noise = shaped_noise[:, :x.shape[1]]
            else:
                # Padding jika terlalu pendek
                shaped_noise = F.pad(shaped_noise, (0, x.shape[1] - shaped_noise.shape[1]))
        
        x = x + shaped_noise

    # 4. Simulate MP3-like pre-echo artifacts in transients
    if random.random() < 0.3:  # Less common but very characteristic
        # Detect transients using energy differences
        frame_size = 1024
        if x.shape[1] > frame_size * 3:  # Need enough frames
            frames = x.unfold(1, frame_size, frame_size // 2)  # Overlapping frames
            frame_energy = torch.mean(frames**2, dim=-1)
            # Energy increase = potential transient
            energy_diff = frame_energy[1:] - frame_energy[:-1]
            # Find positive energy jumps (transients)
            transient_idx = torch.nonzero(
                energy_diff > torch.mean(energy_diff) + torch.std(energy_diff)
            )

            if len(transient_idx) > 0:
                # For selected transients, add pre-echo
                for idx in transient_idx[: min(5, len(transient_idx))]:
                    if random.random() < 0.5:
                        t_idx = idx[0].item() * (frame_size // 2)
                        if t_idx > frame_size:
                            # Extract the transient
                            transient = x[0, t_idx : t_idx + frame_size].clone()
                            # Create attenuated pre-echo
                            pre_echo = transient * random.uniform(0.05, 0.2)
                            # Apply pre-echo before the transient
                            x[0, t_idx - frame_size : t_idx] += pre_echo

    # 5. Apply clipping/limiting like YouTube does to prevent overs
    if random.random() < p_apply:
        peak = torch.max(torch.abs(x))
        if peak > 0.9:
            x = x / peak * random.uniform(0.8, 0.9)

    return torch.clamp(x, -1.0, 1.0)


# -----------------------------
# Sampling helpers (distributions we discussed)
# -----------------------------
def sample_bg_snr_low_mid_high() -> float:
    """40% low (5–10 dB), 45% mid (10–20 dB), 15% high (20–25 dB)."""
    bucket = random.choices(["low", "mid", "high"], weights=[0.40, 0.45, 0.15])[0]
    if bucket == "low":
        return random.uniform(5, 10)
    if bucket == "mid":
        return random.uniform(10, 20)
    return random.uniform(20, 25)


def sample_fg_snr_skew_low() -> float:
    """Foreground/event SNR skewed toward lower SNRs."""
    (a, b) = random.choices(
        [(-5, 0), (0, 5), (5, 10), (10, 15)],
        weights=[0.40, 0.30, 0.20, 0.10],
    )[0]
    return random.uniform(a, b)


def pick_fg_tagged_weighted(
    fg_tagged: List[Tuple[Path, str]], p_babble: float = 0.6
) -> Tuple[Path, str]:
    """Prefer babble with probability p_babble if available."""
    babbles = [p for (p, t) in fg_tagged if t == "babble"]
    others = [p for (p, t) in fg_tagged if t != "babble"]
    if babbles and (not others or random.random() < p_babble):
        return random.choice(babbles), "babble"
    return random.choice(others), "event"


def create_speech_overlap(
    primary_wav: torch.Tensor,
    primary_labels: np.ndarray,
    secondary_speech_pool: List[Path],
    overlap_ratio: float = 0.3,
    snr_range: Tuple[float, float] = (-3, 3),
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Create controlled speech-on-speech overlap for standard VAD training.

    Args:
        primary_wav: Main speech signal [1, T]
        primary_labels: Speech labels for primary signal
        secondary_speech_pool: Pool of secondary speech files
        overlap_ratio: Fraction of segment that should have overlap
        snr_range: SNR range for secondary speech relative to primary

    Returns:
        Mixed audio and updated labels (any speech activity labeled as 1)
    """
    if not secondary_speech_pool:
        return primary_wav, primary_labels

    T = primary_wav.shape[1]
    # Calculate overlap duration in frames - ensure it's not larger than available frames
    max_overlap = min(int(T * overlap_ratio), len(primary_labels) - 1)
    if max_overlap <= 0:
        # Too short for overlap, return original
        return primary_wav, primary_labels

    overlap_duration = max_overlap

    # Find primary speech regions
    speech_frames = np.where(primary_labels == 1)[0]
    if len(speech_frames) == 0:
        return primary_wav, primary_labels

    # Choose overlap timing - prefer overlapping with existing speech for realism
    if len(speech_frames) > 0 and random.random() < 0.7:
        # Overlap with existing speech (70% of the time)
        speech_start_frame = speech_frames[0]
        speech_end_frame = speech_frames[-1]

        # Make sure bounds are valid
        lower_bound = max(0, speech_start_frame - overlap_duration // 4)
        upper_bound = min(len(primary_labels) - overlap_duration, speech_end_frame)

        # Check if valid range exists
        if lower_bound <= upper_bound:
            frame_start = random.randint(lower_bound, upper_bound)
        else:
            # Fallback to random position
            frame_start = random.randint(
                0, max(0, len(primary_labels) - overlap_duration)
            )
    else:
        # Random position (30% of the time)
        max_pos = max(0, len(primary_labels) - overlap_duration)
        frame_start = random.randint(0, max_pos) if max_pos > 0 else 0

    # Convert frame position to audio samples
    audio_start = frame_start * HOP_LENGTH
    audio_end = min(T, audio_start + overlap_duration * HOP_LENGTH)

    # Load secondary speech and get its labels
    secondary_path = random.choice(secondary_speech_pool)
    secondary_wav, secondary_crop_start, secondary_was_padded = load_wav(
        secondary_path, target_len=audio_end - audio_start
    )
    secondary_wav = secondary_wav.to(primary_wav.device)

    # Load secondary speech labels and align them with the cropped audio
    secondary_label_path = Path(
        str(secondary_path)
        .replace("/fleurs/", "/fleurs_r/")
        .replace("\\fleurs\\", "\\fleurs_r\\")
    )
    secondary_label_path = (
        secondary_label_path.parent / "labels" / (secondary_label_path.stem + ".npy")
    )

    if secondary_label_path.exists():
        secondary_labels = np.load(secondary_label_path)
        # Handle label alignment for secondary speech
        if secondary_crop_start is not None:
            secondary_labels = crop_labels_to_match(
                secondary_labels, secondary_crop_start, audio_end - audio_start
            )
        elif secondary_was_padded:
            secondary_labels = pad_labels_to_match(
                secondary_labels, audio_end - audio_start
            )
        # Resample secondary labels to match the overlap duration in frames
        overlap_frames = int(math.ceil((audio_end - audio_start) / HOP_LENGTH))
        secondary_labels = resample_labels_to_frames(secondary_labels, overlap_frames)
    else:
        # Fallback: assume secondary speech is mostly speech
        overlap_frames = int(math.ceil((audio_end - audio_start) / HOP_LENGTH))
        secondary_labels = np.ones(overlap_frames, dtype=np.uint8)

    # Mix at specified SNR
    snr_db = random.uniform(*snr_range)
    primary_segment = primary_wav[:, audio_start:audio_end]

    if primary_segment.shape[1] == secondary_wav.shape[1]:
        mixed_segment = mix_at_snr(primary_segment, secondary_wav, snr_db)
        # Replace the segment in primary wav
        result_wav = primary_wav.clone()
        result_wav[:, audio_start:audio_end] = mixed_segment
    else:
        result_wav = primary_wav

    # Standard VAD approach: Label any speech activity as 1
    # Update labels where secondary speech occurs
    result_labels = primary_labels.copy()
    frame_end = min(len(result_labels), frame_start + len(secondary_labels))

    # Combine primary and secondary labels with logical OR
    # Any region with either primary OR secondary speech should be labeled as 1
    for i in range(len(secondary_labels)):
        if frame_start + i < len(result_labels):
            result_labels[frame_start + i] = max(
                result_labels[frame_start + i], secondary_labels[i]
            )

    return result_wav, result_labels


def create_multi_speaker_overlap(
    primary_wav: torch.Tensor,
    primary_labels: np.ndarray,
    speech_pool: List[Path],
    max_speakers: int = 3,
    overlap_ratio: float = 0.3,
    third_speaker_prob: float = 0.2,
) -> Tuple[torch.Tensor, np.ndarray]:
    """
    Create overlapping speech with multiple speakers (2-3) for realistic scenarios.

    Args:
        primary_wav: Main speech signal [1, T]
        primary_labels: Speech labels for primary signal
        speech_pool: Pool of speech files for additional speakers
        max_speakers: Maximum number of speakers (2 or 3)
        overlap_ratio: Fraction of segment for initial overlap
        third_speaker_prob: Probability of adding a third speaker

    Returns:
        Mixed audio with multiple overlapping speakers and updated labels
    """
    if not speech_pool or len(speech_pool) < 1:
        return primary_wav, primary_labels

    # Start with standard 2-speaker overlap
    wav, labels = create_speech_overlap(
        primary_wav, primary_labels, speech_pool, overlap_ratio
    )

    # Add third speaker with specified probability
    if (
        len(speech_pool) > 1
        and random.random() < third_speaker_prob
        and max_speakers > 2
    ):

        # Create a different speakers pool (sample subset to avoid reusing same files)
        remaining_pool = random.sample(
            speech_pool, min(len(speech_pool), max(30, len(speech_pool) // 3))
        )

        # Add a third speaker with different characteristics
        wav, labels = create_speech_overlap(
            wav,
            labels,
            remaining_pool,
            overlap_ratio=overlap_ratio * 0.7,  # Shorter overlap (70% of original)
            snr_range=(-5, 2),  # Lower SNR (more buried in the mix)
        )

    return wav, labels


def make_clean_positive(
    speech_wav: Path,
    label_npy: Path,
    seg_len: int,
    p_bg: float = 0.5,
    snr_high: Tuple[float, float] = (25.0, 35.0),
    p_reverb: float = 0.3,
    rir_files: Optional[List[Path]] = None,
    bg_pool: Optional[List[Path]] = None,
    apply_specaug: bool = False,
    speech_pool: Optional[List[Path]] = None,
    speech_overlap_prob: float = 0.15,  # Lower for clean samples
    overlap_ratio: float = 0.2,  # Shorter overlap for clean samples
    ava_compression_prob: float = 0.2,  # Lower probability for clean samples
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean-ish positive: 0 or high-SNR background, light reverb, NO foregrounds, no specaug by default."""
    # Load CPU, then move to DEVICE for DSP - with crop alignment fix
    wav, crop_start, was_padded = load_wav(
        speech_wav, target_len=seg_len
    )  # [1, T], crop position, padding flag
    wav = wav.to(DEVICE)
    y = np.load(label_npy)  # labels on CPU

    # Handle label alignment based on audio processing
    if crop_start is not None:
        # Audio was cropped
        y = crop_labels_to_match(y, crop_start, seg_len)
    elif was_padded:
        # Audio was padded (extended)
        y = pad_labels_to_match(y, seg_len)

    # maybe add high-SNR ambience
    if bg_pool and random.random() < p_bg:
        bg, _, _ = load_wav(random.choice(bg_pool))  # ignore crop_start and was_padded
        bg = bg.to(DEVICE)
        wav = mix_at_snr(wav, bg, snr_db=random.uniform(*snr_high))

    # light reverb
    if rir_files and len(rir_files) > 0 and random.random() < p_reverb:
        rir, _, _ = load_wav(
            random.choice(rir_files)
        )  # ignore crop_start and was_padded
        rir = rir.to(DEVICE)
        wav = rir_convolve(wav, rir)

    # Add light speech overlap for clean samples (less aggressive)
    if speech_pool and random.random() < speech_overlap_prob:
        T = wav.shape[1]
        temp_frames = int(math.ceil(T / HOP_LENGTH))
        temp_y = resample_labels_to_frames(y, temp_frames)
        wav, temp_y = create_multi_speaker_overlap(
            wav,
            temp_y,
            speech_pool,
            max_speakers=3,
            overlap_ratio=overlap_ratio,
            third_speaker_prob=0.1,  # Lower chance (10%) for clean samples
        )
        y = temp_y

    # Apply AVASpeech-style compression before feature extraction
    if random.random() < ava_compression_prob:
        wav = simulate_ava_compression(wav)

    feat = to_logmel(wav)  # [n_mels, Tframes] on DEVICE
    Tframes = feat.shape[1]
    y = resample_labels_to_frames(y, Tframes)

    # SpecAugment disabled by default to keep them clean; kept for option symmetry
    if apply_specaug:
        feat = spec_augment(feat)

    return feat.detach().cpu().numpy().astype(np.float32), y.astype(np.uint8)


def make_clean_negative(
    seg_len: int,
    bg_pool: Optional[List[Path]] = None,
    p_silence: float = 0.5,
    p_reverb: float = 0.1,
    rir_files: Optional[List[Path]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Clean-ish negative: either pure silence or quiet ambience (downscaled), light/no reverb, labels=0."""
    if random.random() < p_silence or not bg_pool:
        base = torch.zeros(1, seg_len)  # silence
        crop_start = None  # no cropping for silence
        was_padded = False  # no padding for silence
    else:
        base, crop_start, was_padded = load_wav(
            random.choice(bg_pool), target_len=seg_len
        )
        # downscale to be "quiet"
        rms = torch.sqrt((base**2).mean().clamp_min(1e-12))
        if rms > 0:
            scale = random.uniform(0.02, 0.20) / float(rms)
            base = base * scale

    base = base.to(DEVICE)

    if rir_files and len(rir_files) > 0 and random.random() < p_reverb:
        rir, _, _ = load_wav(
            random.choice(rir_files)
        )  # ignore crop_start and was_padded
        rir = rir.to(DEVICE)
        base = rir_convolve(base, rir)

    feat = to_logmel(base)
    y = np.zeros(
        feat.shape[1], dtype=np.uint8
    )  # Fix #1: Consistent with AVA-Speech (all zeros)
    return feat.detach().cpu().numpy().astype(np.float32), y


def make_positive(
    speech_wav: Path,
    label_npy: Path,
    rir_files: List[Path],
    bg_files: List[Path],
    fg_files: List[Tuple[Path, str]],
    seg_len: int,
    apply_specaug: bool,
    speech_pool: Optional[List[Path]] = None,
    speech_overlap_prob: float = 0.25,
    overlap_ratio: float = 0.3,
    ava_compression_prob: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray]:
    # Load CPU, then move to DEVICE for DSP
    wav, crop_start, was_padded = load_wav(
        speech_wav, target_len=seg_len
    )  # [1, T], crop position, padding flag
    wav = wav.to(DEVICE)
    y = np.load(label_npy)  # labels on CPU

    # Handle label alignment based on audio processing
    if crop_start is not None:
        # Audio was cropped
        y = crop_labels_to_match(y, crop_start, seg_len)
    elif was_padded:
        # Audio was padded (extended)
        y = pad_labels_to_match(y, seg_len)

    # background ambience (low-SNR-heavy)
    if bg_files:
        bg, _, _ = load_wav(random.choice(bg_files))  # ignore crop_start and was_padded
        bg = bg.to(DEVICE)
        wav = mix_at_snr(wav, bg, snr_db=sample_bg_snr_low_mid_high())

    # reverb on DEVICE
    if rir_files and random.random() < 0.9:
        rir, _, _ = load_wav(
            random.choice(rir_files)
        )  # ignore crop_start and was_padded
        rir = rir.to(DEVICE)
        wav = rir_convolve(wav, rir)

    # 0–2 foreground events with probs [0.30, 0.40, 0.30]
    T = wav.shape[1]
    fg_k = random.choices([0, 1, 2], weights=[0.30, 0.40, 0.30])[0]
    for _ in range(fg_k):
        fg_path, fg_tag = pick_fg_tagged_weighted(fg_files, p_babble=0.6)
        dur = random.uniform(0.5, 2.0)
        chunk, _, _ = load_wav(
            fg_path, target_len=int(dur * SR)
        )  # ignore crop_start and was_padded for chunks
        chunk = chunk.to(DEVICE)
        start_s = random.uniform(0.0, max(0.0, (T - 1) / SR - dur))
        insert = torch.zeros_like(wav, device=DEVICE)
        s_idx = int(start_s * SR)
        e_idx = min(T, s_idx + chunk.shape[1])
        insert[:, s_idx:e_idx] = chunk[:, : e_idx - s_idx]
        wav = mix_at_snr(wav, insert, snr_db=sample_fg_snr_skew_low())

        # NEW: Label babble as speech in the corresponding frames
        if fg_tag == "babble":
            # Convert audio positions to frame positions
            frame_start = s_idx // HOP_LENGTH
            frame_end = min(len(y), (e_idx + HOP_LENGTH - 1) // HOP_LENGTH)
            # Mark babble region as speech (1)
            y[frame_start:frame_end] = 1

    # Add controlled speech overlap (multi-speaker dialogue simulation)
    if speech_pool and random.random() < speech_overlap_prob:
        # Convert current labels to frame-level for overlap function
        temp_frames = int(math.ceil(T / HOP_LENGTH))
        temp_y = resample_labels_to_frames(y, temp_frames)
        wav, temp_y = create_multi_speaker_overlap(
            wav,
            temp_y,
            speech_pool,
            max_speakers=3,
            overlap_ratio=overlap_ratio,
            third_speaker_prob=0.2,  # 20% chance of 3rd speaker
        )
        y = temp_y  # Update labels after overlap

    # Apply AVASpeech-style compression (after all mixing but before feature extraction)
    if random.random() < ava_compression_prob:
        wav = simulate_ava_compression(wav)

    # features + labels on DEVICE
    feat = to_logmel(wav)  # [n_mels, Tframes] on DEVICE
    Tframes = feat.shape[1]
    y = resample_labels_to_frames(y, Tframes)

    if apply_specaug:
        feat = spec_augment(feat)  # still on DEVICE

    return feat.detach().cpu().numpy().astype(np.float32), y.astype(np.uint8)


def make_hard_negative(
    rir_files: List[Path],
    bg_groups: Dict[str, List[Path]],  # {"music":[...], "noise":[...], "other":[...]}
    fg_groups: Dict[str, List[Path]],  # {"babble":[...], "other":[...]}
    seg_len: int,
    apply_specaug: bool,
    ava_compression_prob: float = 0.4,
) -> Tuple[np.ndarray, np.ndarray]:
    base_cat = random.choices(["music", "noise", "other"], weights=[0.35, 0.35, 0.30])[
        0
    ]
    base, _, _ = load_wav(
        random.choice(bg_groups[base_cat]), target_len=seg_len
    )  # ignore crop_start and was_padded
    base = base.to(DEVICE)

    if rir_files and random.random() < 0.9:
        rir, _, _ = load_wav(
            random.choice(rir_files)
        )  # ignore crop_start and was_padded
        rir = rir.to(DEVICE)
        base = rir_convolve(base, rir)

    # Initialize all frames as non-speech
    frame_count = int(math.ceil(seg_len / HOP_LENGTH))
    y = np.zeros(frame_count, dtype=np.uint8)

    # Track regions where babble is added
    k = random.choices([1, 2, 3], weights=[0.50, 0.30, 0.20])[0]
    must_babble = (random.random() < 0.60) and len(fg_groups.get("babble", [])) > 0

    def _mix_event(
        wav: torch.Tensor,
        ev_path: Path,
        snr_range: Tuple[float, float],
        is_babble: bool,
    ):
        dur = random.uniform(0.5, 2.0)
        chunk, _, _ = load_wav(ev_path, target_len=int(dur * SR))
        chunk = chunk.to(DEVICE)
        start_s = random.uniform(0.0, max(0.0, (wav.shape[1] - 1) / SR - dur))
        insert = torch.zeros_like(wav, device=DEVICE)
        s_idx = int(start_s * SR)
        e_idx = min(wav.shape[1], s_idx + chunk.shape[1])
        insert[:, s_idx:e_idx] = chunk[:, : e_idx - s_idx]
        a, b = snr_range

        # Mark frames as speech if this is babble
        if is_babble:
            frame_start = s_idx // HOP_LENGTH
            frame_end = min(frame_count, (e_idx + HOP_LENGTH - 1) // HOP_LENGTH)
            y[frame_start:frame_end] = 1

        return mix_at_snr(wav, insert, snr_db=random.uniform(a, b))

    if must_babble:
        babble_path = random.choice(fg_groups["babble"])
        base = _mix_event(base, babble_path, (-5, 5), is_babble=True)
        k -= 1

    pool = fg_groups.get("babble", []) + fg_groups.get("other", [])
    for _ in range(max(0, k)):
        path = random.choice(pool)
        is_babble = "babble" in str(path).replace("\\", "/")
        base = _mix_event(base, path, (-5, 15), is_babble=is_babble)

    # Apply AVASpeech-style compression before feature extraction
    if random.random() < ava_compression_prob:
        base = simulate_ava_compression(base)

    feat = to_logmel(base)
    if apply_specaug:
        feat = spec_augment(feat)

    # Note: y now contains 1 for frames with babble, 0 otherwise
    return feat.detach().cpu().numpy().astype(np.float32), y


def save_pair(idx: int, split: str, out_root: Path, feat: np.ndarray, y: np.ndarray):
    fdir = out_root / "features"
    ldir = out_root / "labels"
    fdir.mkdir(parents=True, exist_ok=True)
    ldir.mkdir(parents=True, exist_ok=True)
    fpath = fdir / f"{split}_{idx:06d}.npy"
    lpath = ldir / f"{split}_{idx:06d}.npy"
    np.save(fpath, feat)
    np.save(lpath, y)
    return Path("features") / fpath.name, Path("labels") / lpath.name


def write_manifest(rows: List[Tuple[Path, Path]], out_csv: Path):
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["feature_path", "label_path"])
        for fp, lp in rows:
            w.writerow([str(fp).replace("\\", "/"), str(lp).replace("\\", "/")])


def main():
    global mel_spec, amp_to_db, DEVICE

    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data_root",
        type=Path,
        help="Root dir containing fleurs/, fleurs_r/, RIRS_NOISES/, musan/, UrbanSound8K/, ESC-50-master/",
        default="D:/belajar/audio/vad/datasets",
    )
    ap.add_argument(
        "--output_dir", type=Path, default="D:/belajar/audio/vad/1.0.0/datasets"
    )
    ap.add_argument("--num_train_samples", type=int, default=200_000)
    ap.add_argument("--num_val_samples", type=int, default=10_000)
    ap.add_argument("--segment_sec", type=float, default=SEGMENT_SEC_DEFAULT)
    ap.add_argument("--hard_negative_ratio", type=float, default=0.4)
    ap.add_argument(
        "--clean_positive_ratio",
        type=float,
        default=0.2,
        help="Ratio of clean positive samples within total positive samples",
    )
    ap.add_argument(
        "--clean_negative_ratio",
        type=float,
        default=0.3,
        help="Ratio of clean negative samples within total negative samples",
    )
    ap.add_argument(
        "--test_light_aug",
        action="store_true",
        help="Apply light augmentation to test samples (light background noise + reverb)",
    )
    ap.add_argument(
        "--speech_overlap_prob",
        type=float,
        default=0.25,
        help="Probability of adding speech overlap to positive samples (AVA-style)",
    )
    ap.add_argument(
        "--overlap_ratio",
        type=float,
        default=0.3,
        help="Fraction of segment duration for speech overlap",
    )
    ap.add_argument(
        "--ava_compression_prob",
        type=float,
        default=0.3,
        help="Probability of applying AVA-style compression to samples (0.0 = disable)",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Use 'cuda' to force GPU, 'cpu' to force CPU, or 'auto' to prefer CUDA if available.",
    )
    args = ap.parse_args()

    set_seed(args.seed)

    # Select device
    if args.device == "cuda":
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cpu":
        DEVICE = torch.device("cpu")
    else:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Speed tip for cuDNN STFT kernels
    if DEVICE.type == "cuda":
        torch.backends.cudnn.benchmark = True

    # Create transforms on DEVICE
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=1 << int(math.ceil(math.log2(WIN_LENGTH))),
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        f_min=20.0,
        f_max=7600.0,
        n_mels=N_MELS,
        power=2.0,
    ).to(DEVICE)
    amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power").to(DEVICE)

    out_root = args.output_dir
    out_root.mkdir(parents=True, exist_ok=True)
    seg_len = int(args.segment_sec * SR)

    # Index sources
    fleurs_wavs = list(Path(args.data_root).glob("fleurs/*/*/*.wav"))
    fleurs_label_map = {
        (p.parent.parent.name, p.parent.name, p.stem): Path(args.data_root)
        / "fleurs_r"
        / p.parent.parent.name
        / p.parent.name
        / "labels"
        / f"{p.stem}.npy"
        for p in fleurs_wavs
    }
    fleurs_split_map: Dict[str, List[Path]] = {}
    for p in fleurs_wavs:
        key = (p.parent.parent.name, p.parent.name, p.stem)
        if fleurs_label_map[key].exists():
            fleurs_split_map.setdefault(p.parent.name, []).append(p)

    rir_files: List[Path] = []
    rir_files += list(
        Path(args.data_root).glob("RIRS_NOISES/real_rirs_isotropic_noises/**/*.wav")
    )
    rir_files += list(Path(args.data_root).glob("RIRS_NOISES/simulated_rirs/**/*.wav"))

    musan_music = list(Path(args.data_root).glob("musan/music/**/*.wav"))
    musan_noise = list(Path(args.data_root).glob("musan/noise/**/*.wav"))
    musan_babble = list(Path(args.data_root).glob("musan/babble/**/*.wav"))
    urbansound: List[Path] = []
    for k in range(1, 11):
        urbansound += list(
            Path(args.data_root).glob(f"UrbanSound8K/audio/fold{k}/**/*.wav")
        )
    esc50 = list(Path(args.data_root).glob("ESC-50-master/audio/*.wav"))

    bg_pool = musan_noise + musan_music + urbansound + esc50
    fg_pool = musan_babble + musan_noise + urbansound + esc50
    fg_tagged = [
        (p, "babble" if "musan/babble" in str(p).replace("\\", "/") else "event")
        for p in fg_pool
    ]

    assert fleurs_split_map.get(
        "train"
    ), "No FLEURS train split found under data_root/fleurs/*/train/*.wav"
    assert fleurs_split_map.get("val"), "No FLEURS val split found"
    assert fleurs_split_map.get("test"), "No FLEURS test split found"
    assert (
        len(bg_pool) > 0 and len(fg_pool) > 0 and len(rir_files) > 0
    ), "Missing noise/RIR data"

    # Group positives by language for uniform-lang sampling
    train_by_lang: Dict[str, List[Path]] = {}
    for p in fleurs_split_map["train"]:
        lang = p.parent.parent.name
        train_by_lang.setdefault(lang, []).append(p)
    langs = list(train_by_lang.keys())

    # Groups for hard negatives
    bg_groups = {
        "music": musan_music,
        "noise": musan_noise,
        "other": urbansound + esc50,
    }
    fg_groups = {"babble": musan_babble, "other": musan_noise + urbansound + esc50}

    # Create speech pool for controlled overlap (use training speech files)
    speech_pool = fleurs_split_map.get("train", [])
    print(f"Speech pool for overlap: {len(speech_pool)} files")

    # TRAIN
    n_total = args.num_train_samples
    n_neg = int(round(n_total * args.hard_negative_ratio))
    n_pos = n_total - n_neg

    # Calculate clean vs regular sample counts
    n_clean_pos = int(round(n_pos * args.clean_positive_ratio))
    n_regular_pos = n_pos - n_clean_pos
    n_clean_neg = int(round(n_neg * args.clean_negative_ratio))
    n_hard_neg = n_neg - n_clean_neg

    print(f"Training samples breakdown:")
    print(f"  Total: {n_total}")
    print(f"  Positive: {n_pos} (Regular: {n_regular_pos}, Clean: {n_clean_pos})")
    print(f"  Negative: {n_neg} (Hard: {n_hard_neg}, Clean: {n_clean_neg})")

    train_rows: List[Tuple[Path, Path]] = []

    # Check if positive samples already exist
    existing_pos_count = 0
    features_dir = out_root / "features"
    labels_dir = out_root / "labels"

    if features_dir.exists() and labels_dir.exists():
        # Look for files matching the pattern train_000001.npy through train_{n_pos:06d}.npy
        for i in range(1, n_pos + 1):
            feat_path = features_dir / f"train_{i:06d}.npy"
            label_path = labels_dir / f"train_{i:06d}.npy"

            if feat_path.exists() and label_path.exists():
                # Add to train_rows with relative paths
                train_rows.append(
                    (
                        Path("features") / feat_path.name,
                        Path("labels") / label_path.name,
                    )
                )
                existing_pos_count += 1
            else:
                # Stop at the first missing file
                break

    print(f"Found {existing_pos_count} existing positive samples")

    # Generate remaining positive samples if needed
    if existing_pos_count < n_pos:
        print(f"Generating {n_pos - existing_pos_count} additional positive samples")

        # Create indices for mixed generation (regular and clean positives)
        remaining_indices = list(range(existing_pos_count + 1, n_pos + 1))

        # Determine how many of remaining should be clean vs regular
        remaining_count = len(remaining_indices)
        remaining_clean = min(
            remaining_count, max(0, n_clean_pos - min(existing_pos_count, n_clean_pos))
        )
        remaining_regular = remaining_count - remaining_clean

        print(
            f"  Remaining breakdown: Regular: {remaining_regular}, Clean: {remaining_clean}"
        )

        # Create a properly randomized list of sample types
        sample_types = ["clean"] * remaining_clean + ["regular"] * remaining_regular
        random.shuffle(sample_types)

        # Generate mixed positive samples
        for idx, i in enumerate(tqdm(remaining_indices, desc="Train positives")):
            lang = random.choice(langs)
            wav_p = random.choice(train_by_lang[lang])
            lbl_p = fleurs_label_map[
                (wav_p.parent.parent.name, wav_p.parent.name, wav_p.stem)
            ]

            # Decide if this should be clean or regular based on shuffled list
            if sample_types[idx] == "clean":
                # Generate clean positive
                feat, y = make_clean_positive(
                    speech_wav=wav_p,
                    label_npy=lbl_p,
                    seg_len=seg_len,
                    p_bg=0.5,
                    snr_high=(25.0, 35.0),
                    p_reverb=0.3,
                    rir_files=rir_files,
                    bg_pool=bg_pool,
                    apply_specaug=False,
                    speech_pool=speech_pool,
                    speech_overlap_prob=args.speech_overlap_prob
                    * 0.6,  # Reduced for clean
                    overlap_ratio=args.overlap_ratio * 0.7,  # Shorter for clean
                    ava_compression_prob=args.ava_compression_prob
                    * 0.5,  # Half probability for clean samples
                )
            else:
                # Generate regular positive
                feat, y = make_positive(
                    wav_p,
                    lbl_p,
                    rir_files,
                    bg_pool,
                    fg_tagged,
                    seg_len,
                    apply_specaug=True,
                    speech_pool=speech_pool,
                    speech_overlap_prob=args.speech_overlap_prob,
                    overlap_ratio=args.overlap_ratio,
                    ava_compression_prob=args.ava_compression_prob,
                )

            fp, lp = save_pair(i, "train", out_root, feat, y)
            train_rows.append((fp, lp))
    else:
        print("All positive samples already exist, skipping generation")

    # Check if negative samples already exist
    existing_neg_count = 0
    if features_dir.exists() and labels_dir.exists():
        # Look for files matching the pattern train_{n_pos+1:06d}.npy through train_{n_total:06d}.npy
        for j in range(n_pos + 1, n_total + 1):
            feat_path = features_dir / f"train_{j:06d}.npy"
            label_path = labels_dir / f"train_{j:06d}.npy"

            if feat_path.exists() and label_path.exists():
                # Add to train_rows with relative paths
                train_rows.append(
                    (
                        Path("features") / feat_path.name,
                        Path("labels") / label_path.name,
                    )
                )
                existing_neg_count += 1
            else:
                # Stop at the first missing file
                break

    print(f"Found {existing_neg_count} existing negative samples")

    # Generate remaining negative samples if needed
    if existing_neg_count < n_neg:
        print(f"Generating {n_neg - existing_neg_count} additional negative samples")

        # Create indices for mixed generation (hard and clean negatives)
        remaining_neg_indices = list(range(n_pos + 1 + existing_neg_count, n_total + 1))

        # Determine how many of remaining should be clean vs hard
        remaining_neg_count = len(remaining_neg_indices)
        remaining_clean_neg = min(
            remaining_neg_count,
            max(0, n_clean_neg - min(existing_neg_count, n_clean_neg)),
        )
        remaining_hard_neg = remaining_neg_count - remaining_clean_neg

        print(
            f"  Remaining breakdown: Hard: {remaining_hard_neg}, Clean: {remaining_clean_neg}"
        )

        # Create a properly randomized list of sample types
        neg_sample_types = ["clean"] * remaining_clean_neg + [
            "hard"
        ] * remaining_hard_neg
        random.shuffle(neg_sample_types)

        # Generate mixed negative samples
        for idx, j in enumerate(tqdm(remaining_neg_indices, desc="Train negatives")):
            if neg_sample_types[idx] == "clean":
                # Generate clean negative
                feat, y = make_clean_negative(
                    seg_len=seg_len,
                    bg_pool=bg_pool,
                    p_silence=0.5,
                    p_reverb=0.1,
                    rir_files=rir_files,
                )
            else:
                # Generate hard negative
                feat, y = make_hard_negative(
                    rir_files,
                    bg_groups,
                    fg_groups,
                    seg_len,
                    apply_specaug=True,
                    ava_compression_prob=args.ava_compression_prob,
                )

            fp, lp = save_pair(j, "train", out_root, feat, y)
            train_rows.append((fp, lp))
    else:
        print("All negative samples already exist, skipping generation")

    write_manifest(train_rows, out_root / "train.csv")

    # VAL (clean-ish, no aug)
    val_rows: List[Tuple[Path, Path]] = []
    val_pool = fleurs_split_map["val"]

    # Group validation samples by language for uniform distribution
    val_by_lang: Dict[str, List[Path]] = {}
    for p in val_pool:
        lang = p.parent.parent.name
        val_by_lang.setdefault(lang, []).append(p)
    val_langs = list(val_by_lang.keys())

    for i in tqdm(range(1, args.num_val_samples + 1), desc="Val clean"):
        # Use uniform language distribution like training
        lang = random.choice(val_langs)
        wav_p = random.choice(val_by_lang[lang])
        lbl_p = fleurs_label_map[
            (wav_p.parent.parent.name, wav_p.parent.name, wav_p.stem)
        ]
        wav, crop_start, was_padded = load_wav(wav_p, target_len=seg_len)
        wav = wav.to(DEVICE)
        y = np.load(lbl_p)

        # Handle label alignment based on audio processing
        if crop_start is not None:
            # Audio was cropped
            y = crop_labels_to_match(y, crop_start, seg_len)
        elif was_padded:
            # Audio was padded (extended)
            y = pad_labels_to_match(y, seg_len)

        feat = to_logmel(wav)
        y = resample_labels_to_frames(y, feat.shape[1])
        fp, lp = save_pair(
            i,
            "val",
            out_root,
            feat.detach().cpu().numpy().astype(np.float32),
            y.astype(np.uint8),
        )
        val_rows.append((fp, lp))
    write_manifest(val_rows, out_root / "val.csv")

    # TEST (preprocess all FLEURS test files)
    test_rows: List[Tuple[Path, Path]] = []
    test_pool = fleurs_split_map["test"]
    idx = 1

    test_desc = (
        "Test preprocess (with light aug)"
        if args.test_light_aug
        else "Test preprocess (clean)"
    )
    for wav_p in tqdm(test_pool, desc=test_desc):
        lbl_p = fleurs_label_map[
            (wav_p.parent.parent.name, wav_p.parent.name, wav_p.stem)
        ]
        wav, _, _ = load_wav(
            wav_p
        )  # full utterance, ignore crop_start and was_padded (no cropping for test)
        wav = wav.to(DEVICE)
        y = np.load(lbl_p)

        # Apply light augmentation if requested
        if args.test_light_aug:
            # Light background noise (high SNR: 20-30 dB)
            if bg_pool and random.random() < 0.3:  # 30% chance
                bg, _, _ = load_wav(random.choice(bg_pool))
                bg = bg.to(DEVICE)
                wav = mix_at_snr(wav, bg, snr_db=random.uniform(20, 30))

            # Light reverb (20% chance)
            if rir_files and random.random() < 0.2:
                rir, _, _ = load_wav(random.choice(rir_files))
                rir = rir.to(DEVICE)
                wav = rir_convolve(wav, rir)

        feat = to_logmel(wav)
        y = resample_labels_to_frames(y, feat.shape[1])
        fp, lp = save_pair(
            idx,
            "test",
            out_root,
            feat.detach().cpu().numpy().astype(np.float32),
            y.astype(np.uint8),
        )
        test_rows.append((fp, lp))
        idx += 1
    write_manifest(test_rows, out_root / "test.csv")


if __name__ == "__main__":
    main()
