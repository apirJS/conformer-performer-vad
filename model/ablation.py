#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ablation.py
Ablation Study: Compare Conformer+Performer vs Standard Conformer vs SileroVAD on FLEURS and AVA-Speech datasets.

Metrics compared:
- Accuracy, Precision, Recall, F1, EER, AUROC (threshold-independent)
- Inference speed (frames/sec, real-time factor)
- GPU memory usage
- Model parameters and complexity

Usage:
    # Evaluate all three models (default) - GPU mode
    python ablation.py \
        --performer_ckpt path/to/performer/best_model.pth \
        --standard_ckpt path/to/standard/best_model.pth \
        --dataset fleurs \
        --batch_size 8 \
        --device cuda
    
    # CPU mode (slower but works without GPU)
    python ablation.py \
        --performer_ckpt path/to/performer/best_model.pth \
        --standard_ckpt path/to/standard/best_model.pth \
        --dataset fleurs \
        --batch_size 1 \
        --device cpu \
        --max_files_per_lang 10
    
    # Evaluate only SileroVAD (no checkpoints needed)
    python ablation.py \
        --models silero \
        --dataset ava \
        --ava_audio_dir path/to/ava_speech \
        --ava_labels_csv path/to/ava_speech_labels_v1.csv \
        --batch_size 8 \
        --device cuda
    
    # Evaluate only Performer and Standard (exclude SileroVAD)
    python ablation.py \
        --performer_ckpt path/to/performer.pth \
        --standard_ckpt path/to/standard.pth \
        --models performer standard \
        --dataset fleurs \
        --batch_size 8
    
    # Evaluate Performer vs SileroVAD on AVA-Speech with 4s chunks
    python ablation.py \
        --performer_ckpt path/to/performer.pth \
        --models performer silero \
        --dataset ava \
        --batch_size 16 \
        --chunk_seconds 4.0
    
    Note: --batch_size controls:
        - For FLEURS: Number of audio files processed in parallel
        - For AVA-Speech (Conformer models): Number of 4-second chunks processed in parallel
        - Higher values = faster inference with better GPU utilization
        - BUT requires more GPU memory
        
    Note: --chunk_seconds controls:
        - For AVA-Speech: Size of audio chunks in seconds (default: 4.0)
        - Long AVA-Speech files are split into chunks for efficient processing
        - Not used for FLEURS (files are short enough to process whole)
        
    For SileroVAD specifically:
        - Files are batched (like Conformer models)
        - Within each file batch, chunks are further batched at 256 chunks/batch
        - This ensures fair comparison across all models
"""
import argparse
import time
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Import model architectures
import sys
sys.path.insert(0, str(Path(__file__).parent))
from train import VADConformerPerformer
from train_standard_conformer import VADStandardConformer

# CPU optimization: Set number of threads for better performance
torch.set_num_threads(4)  # Adjust based on your CPU cores
torch.set_num_interop_threads(4)


def extract_mel_features(audio_path: Path, sample_rate: int = 16000, 
                         n_mels: int = 64, hop_length: int = 160,
                         n_fft: int = 512, win_length: int = 400,
                         start_time: float = None, end_time: float = None) -> torch.Tensor:
    """
    Extract mel spectrogram features at 100fps (10ms hop).
    
    IMPORTANT: Must match training feature extraction exactly:
    - Power spectrogram (power=2.0)
    - Convert to dB scale (AmplitudeToDB)
    - Per-utterance Z-normalization (mean=0, std=1)
    - f_min=20.0, f_max=7600.0
    
    Args:
        audio_path: Path to audio file
        sample_rate: Target sample rate (default: 16000)
        n_mels: Number of mel bins (default: 64)
        hop_length: Hop length in samples (default: 160 = 10ms at 16kHz)
        n_fft: FFT size (default: 512)
        win_length: Window length (default: 400)
        start_time: Start time in seconds (None = from beginning)
        end_time: End time in seconds (None = to end)
    
    Returns:
        mel_normalized: Normalized mel spectrogram [n_mels, T]
    """
    # Load audio (optionally with time bounds)
    if start_time is not None or end_time is not None:
        # Get audio info first
        info = torchaudio.info(str(audio_path))
        original_sr = info.sample_rate
        
        # Convert time to frames
        start_frame = int(start_time * original_sr) if start_time is not None else 0
        num_frames = None
        if end_time is not None:
            end_frame = int(end_time * original_sr)
            num_frames = end_frame - start_frame
        
        # Load specific segment
        waveform, sr = torchaudio.load(str(audio_path), frame_offset=start_frame, num_frames=num_frames)
    else:
        # Load entire file
        waveform, sr = torchaudio.load(str(audio_path))
    
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # Create transforms (same as training)
    mel_spec_transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate, 
        n_fft=n_fft, 
        win_length=win_length,
        hop_length=hop_length, 
        n_mels=n_mels, 
        power=2.0,
        f_min=20.0,
        f_max=7600.0
    )
    amp_to_db = torchaudio.transforms.AmplitudeToDB(stype="power")
    
    # Extract features (same pipeline as training)
    mel_spec = mel_spec_transform(waveform)  # [1, n_mels, T]
    mel_db = amp_to_db(mel_spec + 1e-12)  # Convert to dB
    mel_db = mel_db.squeeze(0)  # [n_mels, T]
    
    # Per-utterance Z-normalization (CRITICAL: matches training)
    mel_normalized = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-6)
    
    return mel_normalized  # [n_mels, T]


def eer_from_scores_fast(y_true: np.ndarray, scores: np.ndarray, max_samples: int = 10000) -> float:
    """
    Fast Equal Error Rate (EER) computation using sampling.
    
    For large datasets (millions of samples), this samples a subset of thresholds
    instead of testing every unique score value.
    
    EER is the point where False Acceptance Rate (FAR) equals False Rejection Rate (FRR).
    Lower is better (0.0 = perfect, 0.5 = random).
    """
    if len(np.unique(y_true)) < 2:
        return 0.5
    
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    
    # Sample thresholds if dataset is large
    all_scores = np.concatenate([pos, neg])
    unique_scores = np.unique(all_scores)
    
    if len(unique_scores) > max_samples:
        # Sample uniformly across the score range
        thresholds = np.linspace(unique_scores.min(), unique_scores.max(), max_samples)
    else:
        thresholds = unique_scores
    
    best_eer = 1.0
    min_diff = 1.0
    
    for thr in thresholds:
        # FAR: False Acceptance Rate (negative examples scored >= threshold)
        far = (neg >= thr).sum() / len(neg)
        # FRR: False Rejection Rate (positive examples scored < threshold)
        frr = (pos < thr).sum() / len(pos)
        
        # Find threshold where FAR ≈ FRR
        diff = abs(far - frr)
        if diff < min_diff:
            min_diff = diff
            best_eer = (far + frr) / 2.0
    
    return float(best_eer)


def find_fleurs_files(audio_base: Path, labels_base: Path, 
                      max_files_per_lang: int = 100) -> List[Tuple[Path, Path, str]]:
    """
    Find matching audio and label files from FLEURS dataset.
    
    Structure:
        audio_base/lang/test/*.wav
        labels_base/lang/test/labels/*.npy
    """
    pairs = []
    
    # Discover all languages
    if not audio_base.exists():
        raise ValueError(f"Audio directory not found: {audio_base}")
    if not labels_base.exists():
        raise ValueError(f"Labels directory not found: {labels_base}")
    
    languages = sorted([d.name for d in audio_base.iterdir() if d.is_dir()])
    print(f"Found {len(languages)} languages in FLEURS dataset")
    
    for lang in tqdm(languages, desc="Collecting files"):
        audio_dir = audio_base / lang / "test"
        label_dir = labels_base / lang / "test" / "labels"
        
        if not audio_dir.exists() or not label_dir.exists():
            continue
        
        audio_files = sorted(audio_dir.glob("*.wav"))
        
        # Limit files per language
        if max_files_per_lang > 0:
            audio_files = audio_files[:max_files_per_lang]
        
        for audio_file in audio_files:
            # Match label file: audio_file.stem + ".npy"
            label_file = label_dir / f"{audio_file.stem}.npy"
            if label_file.exists():
                pairs.append((audio_file, label_file, lang))
    
    print(f"Total pairs found: {len(pairs):,}")
    return pairs


def find_ava_speech_files(audio_dir: Path, labels_csv: Path, 
                          max_files: int = 100) -> List[Tuple[Path, np.ndarray, str]]:
    """
    Find AVA-Speech audio files and generate frame-level labels from CSV.
    
    IMPORTANT: AVA-Speech only labels the 15-30 minute window (900-1800 seconds).
    This function extracts ONLY that labeled segment for evaluation.
    
    Args:
        audio_dir: Directory containing .wav files (e.g., "5BDj0ow5hnA.wav")
        labels_csv: Path to ava_speech_labels_v1.csv
        max_files: Maximum number of files to process
    
    Returns:
        List of tuples: (audio_path, frame_labels, video_id)
        where frame_labels is np.ndarray of shape [T] with 0=no_speech, 1=speech
        Labels cover ONLY the 15-30 minute segment (15 minutes = 90,000 frames at 100fps)
    """
    if not audio_dir.exists():
        raise ValueError(f"AVA-Speech audio directory not found: {audio_dir}")
    if not labels_csv.exists():
        raise ValueError(f"AVA-Speech labels CSV not found: {labels_csv}")
    
    print(f"Loading AVA-Speech labels from: {labels_csv}")
    
    # Read CSV (no header)
    # Format: video_id, start_time, end_time, label
    df = pd.read_csv(labels_csv, header=None, names=['video_id', 'start_time', 'end_time', 'label'])
    
    # Group by video_id
    video_groups = df.groupby('video_id')
    print(f"Found {len(video_groups)} unique videos in labels CSV")
    
    pairs = []
    sample_rate = 16000
    
    # AVA-Speech labeled region: 15:00 to 30:00 (900s to 1800s)
    AVA_START_TIME = 900.0  # 15 minutes in seconds
    AVA_END_TIME = 1800.0   # 30 minutes in seconds
    AVA_DURATION = AVA_END_TIME - AVA_START_TIME  # 900 seconds (15 minutes)
    
    # Get list of video IDs and limit to max_files
    video_ids = list(video_groups.groups.keys())[:max_files]
    
    for video_id in tqdm(video_ids, desc="Processing AVA-Speech files"):
        group = video_groups.get_group(video_id)
        audio_file = audio_dir / f"{video_id}.wav"
        
        if not audio_file.exists():
            continue
        
        try:
            # Load audio to get duration
            info = torchaudio.info(str(audio_file))
            audio_duration = info.num_frames / info.sample_rate
            
            # Verify audio is long enough for AVA-Speech segment
            if audio_duration < AVA_END_TIME:
                print(f"\nWarning: {video_id} too short ({audio_duration:.1f}s < {AVA_END_TIME}s), skipping")
                continue
            
            # Calculate number of frames for the labeled segment (15 minutes at 100fps)
            num_frames = int(AVA_DURATION * 100)  # 90,000 frames for 15 minutes
            
            # Initialize labels as NO_SPEECH (0) for the labeled segment only
            labels = np.zeros(num_frames, dtype=np.float32)
            
            # Fill in speech regions (adjusting timestamps to segment-relative)
            for _, row in group.iterrows():
                start_sec = float(row['start_time'])
                end_sec = float(row['end_time'])
                label_type = row['label']
                
                # Skip labels outside the 15-30 minute window
                if end_sec <= AVA_START_TIME or start_sec >= AVA_END_TIME:
                    continue
                
                # Clip to labeled segment boundaries
                start_sec = max(start_sec, AVA_START_TIME)
                end_sec = min(end_sec, AVA_END_TIME)
                
                # Convert to segment-relative time (0-900s range)
                start_sec_relative = start_sec - AVA_START_TIME
                end_sec_relative = end_sec - AVA_START_TIME
                
                # Convert to frame indices (100fps)
                start_frame = int(start_sec_relative * 100)
                end_frame = int(end_sec_relative * 100)
                
                # Clip to valid range
                start_frame = max(0, min(start_frame, num_frames - 1))
                end_frame = max(0, min(end_frame, num_frames))
                
                # Mark as speech if ANY speech label (CLEAN_SPEECH, SPEECH_WITH_MUSIC, SPEECH_WITH_NOISE)
                # According to AVA-Speech rules: all three are speech labels, NO_SPEECH is the only non-speech
                if label_type in ['CLEAN_SPEECH', 'SPEECH_WITH_MUSIC', 'SPEECH_WITH_NOISE']:
                    labels[start_frame:end_frame] = 1.0
            
            pairs.append((audio_file, labels, video_id))
            
        except Exception as e:
            print(f"\nWarning: Failed to process {video_id}: {e}")
            continue
    
    print(f"Total AVA-Speech files found: {len(pairs):,}")
    return pairs


@torch.no_grad()
def evaluate_model(model: nn.Module, file_pairs: List[Tuple], 
                   device: torch.device, model_name: str, dataset_type: str = "fleurs",
                   batch_size: int = 1, chunk_seconds: float = 4.0) -> Dict:
    """
    Evaluate a model on FLEURS or AVA-Speech dataset with batch inference.
    
    For AVA-Speech, uses 4-second chunking to handle long audio files efficiently.
    
    Args:
        model: The model to evaluate
        file_pairs: List of tuples (audio_path, labels_or_label_path, identifier)
        device: Device to run on
        model_name: Name of the model for display
        dataset_type: "fleurs" or "ava" to handle different label formats
        batch_size: Number of chunks to process in parallel
        chunk_seconds: Length of each chunk in seconds (for AVA-Speech)
    
    Returns:
        Dictionary with metrics, timing, and memory stats.
    """
    model.eval()
    
    all_labels = []
    all_probs = []
    inference_times = []
    feature_times = []
    total_frames = 0
    
    # Memory tracking
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    
    chunk_info = f" (chunk_size={chunk_seconds}s)" if dataset_type == "ava" else ""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name} (batch_size={batch_size}{chunk_info})")
    print(f"{'='*60}")
    
    # For AVA-Speech, process files with chunking
    if dataset_type == "ava":
        chunk_frames = int(chunk_seconds * 100)  # 100fps = 10ms per frame
        
        # AVA-Speech labeled region: 15:00 to 30:00 (900s to 1800s)
        AVA_START_TIME = 900.0  # 15 minutes
        AVA_END_TIME = 1800.0   # 30 minutes
        
        for item in tqdm(file_pairs, desc=f"{model_name}"):
            audio_path, labels, identifier = item
            
            try:
                # Feature extraction for ONLY the labeled segment (15-30 minutes)
                t0_feat = time.perf_counter()
                feats = extract_mel_features(audio_path, start_time=AVA_START_TIME, end_time=AVA_END_TIME)  # [n_mels, T]
                feats = feats.t()  # [T, n_mels]
                feature_time = time.perf_counter() - t0_feat
                
                total_frames_in_file = feats.shape[0]
                
                # Split into chunks
                chunks = []
                chunk_labels = []
                chunk_start_indices = []
                
                for start_idx in range(0, total_frames_in_file, chunk_frames):
                    end_idx = min(start_idx + chunk_frames, total_frames_in_file)
                    chunk_feat = feats[start_idx:end_idx]
                    chunk_label = labels[start_idx:end_idx]
                    
                    chunks.append(chunk_feat)
                    chunk_labels.append(chunk_label)
                    chunk_start_indices.append(start_idx)
                
                # Process chunks in batches
                file_probs = []
                
                num_chunk_batches = (len(chunks) + batch_size - 1) // batch_size
                t0_inf = time.perf_counter()
                
                for chunk_batch_idx in range(num_chunk_batches):
                    batch_start = chunk_batch_idx * batch_size
                    batch_end = min(batch_start + batch_size, len(chunks))
                    batch_chunks = chunks[batch_start:batch_end]
                    
                    # Pad chunks to same length
                    max_chunk_len = max(c.shape[0] for c in batch_chunks)
                    padded_chunks = []
                    chunk_masks = []
                    
                    for chunk in batch_chunks:
                        chunk_len = chunk.shape[0]
                        if chunk_len < max_chunk_len:
                            padding = torch.zeros(max_chunk_len - chunk_len, chunk.shape[1])
                            chunk = torch.cat([chunk, padding], dim=0)
                        
                        padded_chunks.append(chunk)
                        
                        mask = torch.ones(max_chunk_len, dtype=torch.bool)
                        if chunk_len < max_chunk_len:
                            mask[chunk_len:] = False
                        chunk_masks.append(mask)
                    
                    # Stack and move to device
                    batch_tensor = torch.stack(padded_chunks).to(device)
                    mask_tensor = torch.stack(chunk_masks).to(device)
                    
                    # Inference
                    logits = model(batch_tensor, mask_tensor)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    
                    probs = torch.sigmoid(logits).cpu().numpy()
                    
                    # Unpad and collect
                    for i, chunk_len in enumerate([c.shape[0] for c in batch_chunks]):
                        file_probs.append(probs[i, :chunk_len])
                
                inference_time = time.perf_counter() - t0_inf
                
                # Concatenate all chunk predictions for this file
                file_probs_concat = np.concatenate(file_probs)
                
                # Align with labels
                min_len = min(len(file_probs_concat), len(labels))
                file_probs_concat = file_probs_concat[:min_len]
                labels_aligned = labels[:min_len]
                
                all_labels.append(labels_aligned)
                all_probs.append(file_probs_concat)
                total_frames += min_len
                
                # Record timing
                feature_times.append(feature_time)
                inference_times.append(inference_time)
                
            except Exception as e:
                print(f"\nError processing {audio_path}: {e}")
                continue
    
    else:
        # FLEURS: Process in batches (original behavior)
        num_batches = (len(file_pairs) + batch_size - 1) // batch_size
        
        for batch_idx in tqdm(range(num_batches), desc=f"{model_name}"):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(file_pairs))
            batch = file_pairs[start_idx:end_idx]
            
            # Prepare batch data
            batch_feats = []
            batch_labels = []
            batch_lengths = []
            
            # Feature extraction (sequential, but can be optimized later)
            t0_feat = time.perf_counter()
            for item in batch:
                audio_path, label_data, identifier = item
                
                try:
                    # Load labels based on dataset type
                    labels = np.load(label_data, allow_pickle=False)
                    
                    # Extract features
                    feats = extract_mel_features(audio_path)  # [n_mels, T]
                    feats = feats.t()  # [T, n_mels]
                    
                    batch_feats.append(feats)
                    batch_labels.append(labels)
                    batch_lengths.append(feats.shape[0])
                    
                except Exception as e:
                    print(f"\nError processing {audio_path}: {e}")
                    continue
            
            if len(batch_feats) == 0:
                continue
            
            feature_time = time.perf_counter() - t0_feat
            feature_times.append(feature_time / len(batch_feats))  # Per-file time
            
            # Pad sequences to same length for batching
            max_len = max(batch_lengths)
            padded_feats = []
            masks = []
            
            for feats, length in zip(batch_feats, batch_lengths):
                # Pad to max_len
                if length < max_len:
                    padding = torch.zeros(max_len - length, feats.shape[1])
                    feats = torch.cat([feats, padding], dim=0)
                
                padded_feats.append(feats)
                
                # Create mask (True for real data, False for padding)
                mask = torch.ones(max_len, dtype=torch.bool)
                if length < max_len:
                    mask[length:] = False
                masks.append(mask)
            
            # Stack into batch
            batch_feats_tensor = torch.stack(padded_feats).to(device)  # [B, T, n_mels]
            batch_masks_tensor = torch.stack(masks).to(device)  # [B, T]
            
            # Batch inference
            t0_inf = time.perf_counter()
            logits = model(batch_feats_tensor, batch_masks_tensor)  # [B, T]
            if device.type == "cuda":
                torch.cuda.synchronize()
            inference_time = time.perf_counter() - t0_inf
            inference_times.append(inference_time / len(batch_feats))  # Per-file time
            
            probs = torch.sigmoid(logits).cpu().numpy()  # [B, T]
            
            # Unpack batch results
            for i, (prob, labels, length) in enumerate(zip(probs, batch_labels, batch_lengths)):
                # Trim to actual length (remove padding)
                prob = prob[:length]
                
                # Align labels and predictions
                min_len = min(len(prob), len(labels))
                prob = prob[:min_len]
                labels_aligned = labels[:min_len]
                
                all_labels.append(labels_aligned)
                all_probs.append(prob)
                total_frames += min_len
    
    # Concatenate all predictions (with progress feedback)
    print(f"\n📊 Computing metrics for {len(all_labels):,} files ({total_frames:,} frames)...")
    print("   [1/5] Concatenating predictions...")
    t_start = time.perf_counter()
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s (data size: {all_labels.nbytes / (1024**2):.1f} MB)")
    
    # Compute metrics at threshold 0.5
    print("   [2/5] Computing threshold-based metrics (Acc, Prec, Rec, F1)...")
    t_start = time.perf_counter()
    all_preds = (all_probs >= 0.5).astype(int)
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    
    # Threshold-independent metrics
    print("   [3/5] Computing AUROC...")
    t_start = time.perf_counter()
    try:
        auroc = roc_auc_score(all_labels, all_probs)
        print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    except Exception as e:
        print(f"   ⚠ Warning: AUROC computation failed: {e}")
        auroc = 0.5
    
    print("   [4/5] Computing EER (this may take a moment)...")
    t_start = time.perf_counter()
    eer = eer_from_scores_fast(all_labels, all_probs, max_samples=10000)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    
    # Timing statistics
    print("   [5/5] Computing speed metrics...")
    avg_feature_time = np.mean(feature_times)
    avg_inference_time = np.mean(inference_times)
    total_time = sum(feature_times) + sum(inference_times)
    
    fps = total_frames / sum(inference_times)  # Frames per second
    
    # Real-time factor (RTF): processing_time / audio_duration
    # At 100fps, 1 second audio = 100 frames
    audio_duration = total_frames / 100.0  # seconds
    rtf = total_time / audio_duration
    
    # Memory usage
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_memory_mb = 0.0
    
    print("   ✅ All metrics computed!")
    
    results = {
        "model": model_name,
        "files_processed": len(file_pairs),
        "total_frames": total_frames,
        
        # Metrics
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auroc": float(auroc),
        "eer": float(eer),
        
        # Speed
        "avg_feature_time_ms": float(avg_feature_time * 1000),
        "avg_inference_time_ms": float(avg_inference_time * 1000),
        "frames_per_second": float(fps),
        "real_time_factor": float(rtf),
        
        # Memory
        "peak_memory_mb": float(peak_memory_mb),
    }
    
    return results


@torch.no_grad()
def evaluate_silero_vad(model, file_pairs: List[Tuple], 
                        device: torch.device, model_name: str = "SileroVAD", 
                        dataset_type: str = "fleurs", batch_size: int = 8) -> Dict:
    """
    Evaluate SileroVAD model on FLEURS or AVA-Speech dataset with TRUE batch processing.
    
    NOW processes multiple files in parallel (like Conformer models) for fair comparison.
    
    Args:
        model: SileroVAD model
        file_pairs: List of tuples (audio_path, labels_or_label_path, identifier)
        device: Device to run on (cuda or cpu)
        model_name: Name of the model for display
        dataset_type: "fleurs" or "ava" to handle different label formats
        batch_size: Number of FILES to process in parallel (matches Conformer models)
    
    Returns:
        Dictionary with metrics, timing, and memory stats.
    """
    model.eval()
    
    all_labels = []
    all_probs = []
    inference_times = []
    feature_times = []  # For compatibility (audio loading time)
    total_frames = 0
    
    # Memory tracking
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()
    
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name} (batch_size={batch_size} files)")
    print(f"{'='*60}")
    
    # SileroVAD parameters
    sample_rate = 16000
    window_samples = 512  # Silero's window size (32ms at 16kHz)
    hop_samples = 160  # 10ms hop for 100fps output
    
    # AVA-Speech labeled region: 15:00 to 30:00 (900s to 1800s)
    AVA_START_TIME = 900.0  # 15 minutes
    AVA_END_TIME = 1800.0   # 30 minutes
    AVA_DURATION = AVA_END_TIME - AVA_START_TIME  # 900 seconds
    
    # Process in batches (multiple files in parallel)
    num_batches = (len(file_pairs) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc=f"{model_name}"):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, len(file_pairs))
        batch = file_pairs[start_idx:end_idx]
        
        # Prepare batch data
        batch_waveforms = []
        batch_labels = []
        batch_expected_frames = []
        
        # Load audio files in batch
        t0_feat = time.perf_counter()
        for item in batch:
            audio_path, label_data, identifier = item
            
            try:
                # Load labels based on dataset type
                if dataset_type == "fleurs":
                    labels = np.load(label_data, allow_pickle=False)
                else:  # ava
                    labels = label_data
                
                # Load audio (for AVA-Speech, load only the labeled segment)
                if dataset_type == "ava":
                    # Load only 15-30 minute segment
                    info = torchaudio.info(str(audio_path))
                    original_sr = info.sample_rate
                    start_frame = int(AVA_START_TIME * original_sr)
                    num_frames = int(AVA_DURATION * original_sr)
                    
                    waveform, sr = torchaudio.load(str(audio_path), frame_offset=start_frame, num_frames=num_frames)
                else:
                    # Load entire file for FLEURS
                    waveform, sr = torchaudio.load(str(audio_path))
                
                if sr != sample_rate:
                    waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
                if waveform.shape[0] > 1:
                    waveform = waveform.mean(dim=0, keepdim=True)
                waveform = waveform.squeeze(0)  # [num_samples]
                
                # Calculate expected frames
                audio_duration = len(waveform) / sample_rate
                expected_frames = int(audio_duration * 100) + 1
                
                batch_waveforms.append(waveform)
                batch_labels.append(labels)
                batch_expected_frames.append(expected_frames)
                
            except Exception as e:
                print(f"\nError loading {audio_path}: {e}")
                continue
        
        if len(batch_waveforms) == 0:
            continue
        
        feature_time = time.perf_counter() - t0_feat
        feature_times.append(feature_time / len(batch_waveforms))  # Per-file time
        
        # Extract ALL chunks from ALL files in the batch
        all_chunks = []
        chunk_file_mapping = []  # Track which chunk belongs to which file
        
        for file_idx, waveform in enumerate(batch_waveforms):
            # Pad waveform if too short
            total_samples = len(waveform)
            if total_samples < window_samples:
                waveform = torch.nn.functional.pad(waveform, (0, window_samples - total_samples))
                total_samples = window_samples
            
            waveform = waveform.to(device)
            
            # Extract chunks with sliding window
            for start in range(0, total_samples, hop_samples):
                end = min(start + window_samples, total_samples)
                window = waveform[start:end]
                
                # Pad if needed
                if len(window) < window_samples:
                    window = torch.nn.functional.pad(window, (0, window_samples - len(window)))
                
                all_chunks.append(window)
                chunk_file_mapping.append(file_idx)
        
        # Batch inference on ALL chunks from ALL files
        t0_inf = time.perf_counter()
        
        # Process chunks in large batches for maximum GPU utilization
        chunk_batch_size = 256  # Process 256 chunks at once
        all_chunk_probs = []
        
        for i in range(0, len(all_chunks), chunk_batch_size):
            chunk_batch = all_chunks[i:i+chunk_batch_size]
            chunk_batch_tensor = torch.stack(chunk_batch)  # [chunk_batch_size, 512]
            
            try:
                batch_probs = model(chunk_batch_tensor, sample_rate)
                batch_probs_np = batch_probs.cpu().numpy()
                
                # Handle different output shapes
                if batch_probs_np.ndim == 2:
                    # If 2D, take the last column (speech probability)
                    batch_probs_np = batch_probs_np[:, -1]
                elif batch_probs_np.ndim == 1:
                    # Already 1D, use as-is
                    pass
                else:
                    # Unexpected shape, flatten
                    batch_probs_np = batch_probs_np.flatten()
                
                all_chunk_probs.extend(batch_probs_np.tolist())
            except Exception as e:
                # Fallback: process one by one
                for chunk in chunk_batch:
                    try:
                        prob = model(chunk.unsqueeze(0), sample_rate)
                        prob_np = prob.cpu().numpy()
                        
                        # Handle different output shapes
                        if prob_np.ndim == 2:
                            prob_val = float(prob_np[0, -1])
                        elif prob_np.ndim == 1:
                            prob_val = float(prob_np[0])
                        else:
                            prob_val = float(prob_np.flatten()[0])
                        
                        all_chunk_probs.append(prob_val)
                    except:
                        all_chunk_probs.append(0.0)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        inference_time = time.perf_counter() - t0_inf
        inference_times.append(inference_time / len(batch_waveforms))  # Per-file time
        
        # Reorganize predictions back to per-file format
        file_probs = [[] for _ in range(len(batch_waveforms))]
        for chunk_idx, file_idx in enumerate(chunk_file_mapping):
            file_probs[file_idx].append(all_chunk_probs[chunk_idx])
        
        # Process each file's predictions
        for file_idx, (probs, labels, expected_frames) in enumerate(
            zip(file_probs, batch_labels, batch_expected_frames)
        ):
            # Convert to numpy array
            probs = np.array(probs, dtype=np.float32)
            
            # Align predictions to expected frames
            if len(probs) < expected_frames:
                # Pad with last value
                probs = np.pad(probs, (0, expected_frames - len(probs)), mode='edge')
            elif len(probs) > expected_frames:
                # Truncate
                probs = probs[:expected_frames]
            
            # Align labels and predictions
            min_len = min(len(probs), len(labels))
            probs = probs[:min_len]
            labels_aligned = labels[:min_len]
            
            all_labels.append(labels_aligned)
            all_probs.append(probs)
            total_frames += min_len
    
    # Concatenate all predictions
    print(f"\n📊 Computing metrics for {len(all_labels):,} files ({total_frames:,} frames)...")
    print("   [1/5] Concatenating predictions...")
    t_start = time.perf_counter()
    all_labels = np.concatenate(all_labels)
    all_probs = np.concatenate(all_probs)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s (data size: {all_labels.nbytes / (1024**2):.1f} MB)")
    
    # Compute metrics at threshold 0.5
    print("   [2/5] Computing threshold-based metrics (Acc, Prec, Rec, F1)...")
    t_start = time.perf_counter()
    all_preds = (all_probs >= 0.5).astype(int)
    
    acc = accuracy_score(all_labels, all_preds)
    prec = precision_score(all_labels, all_preds, zero_division=0)
    rec = recall_score(all_labels, all_preds, zero_division=0)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    
    # Threshold-independent metrics
    print("   [3/5] Computing AUROC...")
    t_start = time.perf_counter()
    try:
        auroc = roc_auc_score(all_labels, all_probs)
        print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    except Exception as e:
        print(f"   ⚠ Warning: AUROC computation failed: {e}")
        auroc = 0.5
    
    print("   [4/5] Computing EER (this may take a moment)...")
    t_start = time.perf_counter()
    eer = eer_from_scores_fast(all_labels, all_probs, max_samples=10000)
    print(f"   ✓ Done in {time.perf_counter() - t_start:.2f}s")
    
    # Timing statistics
    print("   [5/5] Computing speed metrics...")
    avg_feature_time = np.mean(feature_times)
    avg_inference_time = np.mean(inference_times)
    total_time = sum(feature_times) + sum(inference_times)
    
    fps = total_frames / sum(inference_times) if sum(inference_times) > 0 else 0.0
    
    # Real-time factor (RTF): processing_time / audio_duration
    # At 100fps, 1 second audio = 100 frames
    audio_duration = total_frames / 100.0  # seconds
    rtf = total_time / audio_duration if audio_duration > 0 else 0.0
    
    # Memory usage
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024**2)
    else:
        peak_memory_mb = 0.0
    
    print("   ✅ All metrics computed!")
    
    results = {
        "model": model_name,
        "files_processed": len(file_pairs),
        "total_frames": total_frames,
        
        # Metrics
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auroc": float(auroc),
        "eer": float(eer),
        
        # Speed
        "avg_feature_time_ms": float(avg_feature_time * 1000),
        "avg_inference_time_ms": float(avg_inference_time * 1000),
        "frames_per_second": float(fps),
        "real_time_factor": float(rtf),
        
        # Memory
        "peak_memory_mb": float(peak_memory_mb),
    }
    
    return results


def print_comparison_table(performer_results: Dict, standard_results: Dict, silero_results: Dict = None, device: torch.device = None):
    """Print a nice comparison table."""
    has_silero = silero_results is not None
    is_cuda = device is not None and device.type == "cuda"
    
    print(f"\n{'='*100}")
    if has_silero:
        print("ABLATION STUDY RESULTS: Conformer+Performer vs Standard Conformer vs SileroVAD")
    else:
        print("ABLATION STUDY RESULTS: Conformer+Performer vs Standard Conformer")
    print(f"{'='*100}\n")
    
    # Metrics comparison
    print("📊 METRICS (Threshold = 0.5)")
    if has_silero:
        print(f"{'Metric':<15} {'Performer':<15} {'Standard':<15} {'SileroVAD':<15} {'Best':<15}")
        print("-" * 75)
    else:
        print(f"{'Metric':<15} {'Performer':<15} {'Standard':<15} {'Δ':<15}")
        print("-" * 60)
    
    metrics = ["accuracy", "precision", "recall", "f1"]
    for metric in metrics:
        p_val = performer_results[metric]
        s_val = standard_results[metric]
        
        if has_silero:
            si_val = silero_results[metric]
            best_val = max(p_val, s_val, si_val)
            best_model = "P" if p_val == best_val else ("S" if s_val == best_val else "Si")
            print(f"{metric.capitalize():<15} {p_val:<15.4f} {s_val:<15.4f} {si_val:<15.4f} {best_model:<15}")
        else:
            delta = p_val - s_val
            delta_str = f"{delta:+.4f}" if delta != 0 else "0.0000"
            print(f"{metric.capitalize():<15} {p_val:<15.4f} {s_val:<15.4f} {delta_str:<15}")
    
    print()
    print("📈 THRESHOLD-INDEPENDENT METRICS")
    if has_silero:
        print(f"{'Metric':<15} {'Performer':<15} {'Standard':<15} {'SileroVAD':<15} {'Best':<15}")
        print("-" * 75)
    else:
        print(f"{'Metric':<15} {'Performer':<15} {'Standard':<15} {'Δ':<15}")
        print("-" * 60)
    
    # AUROC (higher is better)
    p_auroc = performer_results["auroc"]
    s_auroc = standard_results["auroc"]
    
    if has_silero:
        si_auroc = silero_results["auroc"]
        best_auroc = max(p_auroc, s_auroc, si_auroc)
        best_model = "P" if p_auroc == best_auroc else ("S" if s_auroc == best_auroc else "Si")
        print(f"{'AUROC':<15} {p_auroc:<15.4f} {s_auroc:<15.4f} {si_auroc:<15.4f} {best_model:<15}")
    else:
        delta_auroc = p_auroc - s_auroc
        print(f"{'AUROC':<15} {p_auroc:<15.4f} {s_auroc:<15.4f} {delta_auroc:+.4f}")
    
    # EER (lower is better)
    p_eer = performer_results["eer"]
    s_eer = standard_results["eer"]
    
    if has_silero:
        si_eer = silero_results["eer"]
        best_eer = min(p_eer, s_eer, si_eer)
        best_model = "P" if p_eer == best_eer else ("S" if s_eer == best_eer else "Si")
        print(f"{'EER':<15} {p_eer:<15.4f} {s_eer:<15.4f} {si_eer:<15.4f} {best_model + ' (lower better)':<15}")
    else:
        delta_eer = p_eer - s_eer
        print(f"{'EER':<15} {p_eer:<15.4f} {s_eer:<15.4f} {delta_eer:+.4f} {'(lower better)'}")
    
    print()
    print("⚡ SPEED COMPARISON")
    if has_silero:
        print(f"{'Metric':<25} {'Performer':<15} {'Standard':<15} {'SileroVAD':<15} {'Best':<15}")
        print("-" * 85)
    else:
        print(f"{'Metric':<25} {'Performer':<15} {'Standard':<15} {'Speedup':<15}")
        print("-" * 70)
    
    # Feature extraction (SileroVAD doesn't need this)
    p_feat = performer_results["avg_feature_time_ms"]
    s_feat = standard_results["avg_feature_time_ms"]
    
    if has_silero:
        print(f"{'Feature Extract (ms)':<25} {p_feat:<15.2f} {s_feat:<15.2f} {'N/A':<15} {'-':<15}")
    else:
        print(f"{'Feature Extract (ms)':<25} {p_feat:<15.2f} {s_feat:<15.2f} {'-':<15}")
    
    # Inference time
    p_inf = performer_results["avg_inference_time_ms"]
    s_inf = standard_results["avg_inference_time_ms"]
    
    if has_silero:
        si_inf = silero_results["avg_inference_time_ms"]
        best_inf = min(p_inf, s_inf, si_inf)
        best_model = "P" if p_inf == best_inf else ("S" if s_inf == best_inf else "Si")
        print(f"{'Inference Time (ms)':<25} {p_inf:<15.2f} {s_inf:<15.2f} {si_inf:<15.2f} {best_model:<15}")
    else:
        speedup = s_inf / p_inf if p_inf > 0 else 1.0
        print(f"{'Inference Time (ms)':<25} {p_inf:<15.2f} {s_inf:<15.2f} {speedup:<15.2f}x")
    
    # Frames per second
    p_fps = performer_results["frames_per_second"]
    s_fps = standard_results["frames_per_second"]
    
    if has_silero:
        si_fps = silero_results["frames_per_second"]
        best_fps = max(p_fps, s_fps, si_fps)
        best_model = "P" if p_fps == best_fps else ("S" if s_fps == best_fps else "Si")
        print(f"{'Frames/Second':<25} {p_fps:<15.1f} {s_fps:<15.1f} {si_fps:<15.1f} {best_model:<15}")
    else:
        fps_ratio = p_fps / s_fps if s_fps > 0 else 1.0
        print(f"{'Frames/Second':<25} {p_fps:<15.1f} {s_fps:<15.1f} {fps_ratio:<15.2f}x")
    
    # Real-time factor
    p_rtf = performer_results["real_time_factor"]
    s_rtf = standard_results["real_time_factor"]
    
    if has_silero:
        si_rtf = silero_results["real_time_factor"]
        print(f"{'Real-Time Factor':<25} {p_rtf:<15.3f} {s_rtf:<15.3f} {si_rtf:<15.3f}")
    else:
        print(f"{'Real-Time Factor':<25} {p_rtf:<15.3f} {s_rtf:<15.3f}")
    print(f"  {'(< 1.0 = faster than real-time)'}")
    
    print()
    print("💾 MEMORY USAGE")
    if has_silero:
        print(f"{'Metric':<25} {'Performer':<15} {'Standard':<15} {'SileroVAD':<15} {'Best':<15}")
        print("-" * 85)
    else:
        print(f"{'Metric':<25} {'Performer':<15} {'Standard':<15} {'Δ':<15}")
        print("-" * 70)
    
    p_mem = performer_results["peak_memory_mb"]
    s_mem = standard_results["peak_memory_mb"]
    
    # Label changes based on device type
    mem_label = "Peak GPU Memory (MB)" if is_cuda else "Peak Memory (MB)"
    
    if has_silero:
        si_mem = silero_results["peak_memory_mb"]
        best_mem = min(p_mem, s_mem, si_mem)
        best_model = "P" if p_mem == best_mem else ("S" if s_mem == best_mem else "Si")
        print(f"{mem_label:<25} {p_mem:<15.1f} {s_mem:<15.1f} {si_mem:<15.1f} {best_model:<15}")
    else:
        delta_mem = p_mem - s_mem
        print(f"{mem_label:<25} {p_mem:<15.1f} {s_mem:<15.1f} {delta_mem:+.1f}")
    
    print()
    print("📝 SUMMARY")
    print("-" * 85)
    
    # Accuracy winner
    if has_silero:
        si_auroc = silero_results["auroc"]
        best_auroc = max(p_auroc, s_auroc, si_auroc)
        if p_auroc == best_auroc:
            acc_winner = "Performer"
        elif s_auroc == best_auroc:
            acc_winner = "Standard"
        else:
            acc_winner = "SileroVAD"
        acc_margin = (best_auroc - min(p_auroc, s_auroc, si_auroc)) / min(p_auroc, s_auroc, si_auroc) * 100
    else:
        if p_auroc > s_auroc:
            acc_winner = "Performer"
            acc_margin = (p_auroc - s_auroc) / s_auroc * 100
        else:
            acc_winner = "Standard"
            acc_margin = (s_auroc - p_auroc) / p_auroc * 100
    
    print(f"✓ Best Accuracy: {acc_winner} (+{acc_margin:.2f}% AUROC)")
    
    # Speed winner
    if has_silero:
        si_inf = silero_results["avg_inference_time_ms"]
        best_inf = min(p_inf, s_inf, si_inf)
        if p_inf == best_inf:
            speed_winner = "Performer"
        elif s_inf == best_inf:
            speed_winner = "Standard"
        else:
            speed_winner = "SileroVAD"
        speedup = max(p_inf, s_inf, si_inf) / best_inf
        print(f"✓ Best Speed: {speed_winner} ({speedup:.2f}x faster)")
    else:
        speedup = s_inf / p_inf if p_inf > 0 else 1.0
        if speedup > 1.0:
            print(f"✓ Best Speed: Performer ({speedup:.2f}x faster)")
        else:
            print(f"✓ Best Speed: Standard ({1/speedup:.2f}x faster)")
    
    # Memory winner
    if has_silero:
        si_mem = silero_results["peak_memory_mb"]
        best_mem = min(p_mem, s_mem, si_mem)
        if p_mem == best_mem:
            mem_winner = "Performer"
        elif s_mem == best_mem:
            mem_winner = "Standard"
        else:
            mem_winner = "SileroVAD"
        mem_saving = max(p_mem, s_mem, si_mem) - best_mem
        print(f"✓ Lower Memory: {mem_winner} ({mem_saving:.1f} MB less)")
    else:
        delta_mem = p_mem - s_mem
        if delta_mem < 0:
            print(f"✓ Lower Memory: Performer ({abs(delta_mem):.1f} MB less)")
        else:
            print(f"✓ Lower Memory: Standard ({abs(delta_mem):.1f} MB less)")
    
    print()
    print("🎯 COMPLEXITY COMPARISON")
    print("-" * 85)
    print(f"Performer:  O(n) attention complexity")
    print(f"Standard:   O(n²) attention complexity")
    if has_silero:
        print(f"SileroVAD:  RNN-based (O(n) sequential complexity)")
    print()
    avg_seq_len = int(performer_results['total_frames']/performer_results['files_processed'])
    print(f"For sequence length n={avg_seq_len}:")
    print(f"  Performer: ~{avg_seq_len} operations per frame")
    print(f"  Standard:  ~{avg_seq_len**2} operations per frame")
    if has_silero:
        print(f"  SileroVAD: ~constant (RNN hidden state)")
    
    print(f"\n{'='*100}\n")


def main():
    parser = argparse.ArgumentParser(description="Ablation Study: Conformer+Performer vs Standard Conformer vs SileroVAD")
    
    # Model checkpoints
    parser.add_argument("--performer_ckpt", type=Path,
                        help="Path to Performer model checkpoint (.pth)")
    parser.add_argument("--standard_ckpt", type=Path,
                        help="Path to Standard Conformer checkpoint (.pth)")
    
    # Model selection
    parser.add_argument("--models", type=str, nargs="+", 
                        default=["performer", "standard", "silero"],
                        choices=["performer", "standard", "silero"],
                        help="Models to evaluate (default: all three)")
    
    # Dataset selection
    parser.add_argument("--dataset", type=str, default="fleurs", 
                        choices=["fleurs", "ava", "both"],
                        help="Dataset to evaluate on: fleurs, ava, or both")
    
    # FLEURS dataset paths
    parser.add_argument("--fleurs_audio_dir", type=Path, 
                        default=Path("D:/belajar/audio/vad/datasets/fleurs"),
                        help="FLEURS audio directory (contains lang/test/*.wav)")
    parser.add_argument("--fleurs_labels_dir", type=Path,
                        default=Path("D:/belajar/audio/vad/datasets/fleurs_r"),
                        help="FLEURS labels directory (contains lang/test/labels/*.npy)")
    parser.add_argument("--max_files_per_lang", type=int, default=100,
                        help="Max files per language for FLEURS (0 = all files)")
    
    # AVA-Speech dataset paths
    parser.add_argument("--ava_audio_dir", type=Path,
                        default=Path("D:/belajar/audio/vad/datasets/ava_speech"),
                        help="AVA-Speech audio directory (contains video_id.wav files)")
    parser.add_argument("--ava_labels_csv", type=Path,
                        default=Path("D:/belajar/audio/vad/datasets/ava_speech/ava_speech_labels_v1.csv"),
                        help="AVA-Speech labels CSV file")
    parser.add_argument("--max_ava_files", type=int, default=0,
                        help="Max files to process for AVA-Speech (0 = all files)")
    
    # Evaluation settings
    parser.add_argument("--device", type=str, default="cuda",
                        choices=["cuda", "cpu"])
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for inference (higher = faster but more memory)")
    parser.add_argument("--chunk_seconds", type=float, default=2.0,
                        help="Chunk size in seconds for AVA-Speech evaluation (default: 4.0)")
    
    # Model architecture (must match training)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=2)
    parser.add_argument("--n_layers", type=int, default=4)
    parser.add_argument("--kernel_size", type=int, default=31)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--nb_features", type=int, default=None,
                        help="Performer random features (None = d_model // 2, recommended)")
    
    # Output
    parser.add_argument("--output_dir", type=Path,
                        default=Path("D:/belajar/audio/vad/1.0.0/ablation_results"))
    
    args = parser.parse_args()
    
    # Validate model selection
    eval_performer = "performer" in args.models
    eval_standard = "standard" in args.models
    eval_silero = "silero" in args.models
    
    # Check required checkpoints
    if eval_performer and not args.performer_ckpt:
        parser.error("--performer_ckpt is required when evaluating performer model")
    if eval_standard and not args.standard_ckpt:
        parser.error("--standard_ckpt is required when evaluating standard model")
    
    # Need at least one model
    if not (eval_performer or eval_standard or eval_silero):
        parser.error("Must specify at least one model to evaluate")
    
    # Setup
    device = torch.device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Device: {device}")
    print(f"Output directory: {args.output_dir}")
    print(f"Dataset: {args.dataset}")
    print(f"Models to evaluate: {', '.join(args.models)}")
    
    # Collect dataset files
    file_pairs = []
    dataset_type = args.dataset
    dataset_name = ""
    
    if args.dataset == "fleurs" or args.dataset == "both":
        print("\nCollecting FLEURS dataset files...")
        fleurs_pairs = find_fleurs_files(
            args.fleurs_audio_dir,
            args.fleurs_labels_dir,
            args.max_files_per_lang
        )
        if args.dataset == "fleurs":
            file_pairs = fleurs_pairs
            dataset_type = "fleurs"
            dataset_name = "FLEURS"
    
    if args.dataset == "ava" or args.dataset == "both":
        print("\nCollecting AVA-Speech dataset files...")
        ava_pairs = find_ava_speech_files(
            args.ava_audio_dir,
            args.ava_labels_csv,
            args.max_ava_files if args.max_ava_files > 0 else 999999
        )
        if args.dataset == "ava":
            file_pairs = ava_pairs
            dataset_type = "ava"
            dataset_name = "AVA-Speech"
        elif args.dataset == "both":
            # For "both", we'll run separate evaluations
            pass
    
    if args.dataset != "both" and len(file_pairs) == 0:
        raise ValueError(f"No files found for dataset '{args.dataset}'! Check paths.")
    
    # Load models
    print("\nLoading models...")
    
    performer_model = None
    performer_params = 0
    standard_model = None
    standard_params = 0
    silero_model = None
    silero_params = 0
    
    # Performer model
    if eval_performer:
        print(f"Loading Performer from: {args.performer_ckpt}")
        
        # Auto-calculate nb_features if not specified (matches training)
        nb_features = args.nb_features if args.nb_features is not None else args.d_model // 2
        print(f"  Performer nb_features: {nb_features} (d_model={args.d_model})")
        
        performer_model = VADConformerPerformer(
            n_mels=64, d_model=args.d_model, n_heads=args.n_heads,
            d_ff=4*args.d_model, n_layers=args.n_layers,
            kernel_size=args.kernel_size, dropout=args.dropout,
            nb_features=nb_features
        ).to(device)
        
        # Load checkpoint and extract model state dict
        performer_checkpoint = torch.load(args.performer_ckpt, map_location=device, weights_only=False)
        if isinstance(performer_checkpoint, dict) and "model" in performer_checkpoint:
            performer_state = performer_checkpoint["model"]
            print(f"  Loaded from checkpoint (epoch {performer_checkpoint.get('epoch', '?')})")
        else:
            performer_state = performer_checkpoint
            print("  Loaded standalone model weights")
        
        performer_model.load_state_dict(performer_state)
        performer_params = sum(p.numel() for p in performer_model.parameters())
        print(f"Performer parameters: {performer_params:,}")
        
        # CPU optimization: Apply dynamic quantization
        if device.type == "cpu":
            print("  Applying dynamic quantization for CPU speedup...")
            performer_model = torch.quantization.quantize_dynamic(
                performer_model, {torch.nn.Linear}, dtype=torch.qint8
            )
            print("  ✓ Quantization applied (2-4x speedup expected)")
    
    # Standard Conformer model
    if eval_standard:
        print(f"Loading Standard Conformer from: {args.standard_ckpt}")
        standard_model = VADStandardConformer(
            n_mels=64, d_model=args.d_model, n_heads=args.n_heads,
            d_ff=4*args.d_model, n_layers=args.n_layers,
            kernel_size=args.kernel_size, dropout=args.dropout
        ).to(device)
        
        # Load checkpoint and extract model state dict
        standard_checkpoint = torch.load(args.standard_ckpt, map_location=device, weights_only=False)
        if isinstance(standard_checkpoint, dict) and "model" in standard_checkpoint:
            standard_state = standard_checkpoint["model"]
            print(f"  Loaded from checkpoint (epoch {standard_checkpoint.get('epoch', '?')})")
        else:
            standard_state = standard_checkpoint
            print("  Loaded standalone model weights")
        
        standard_model.load_state_dict(standard_state)
        standard_params = sum(p.numel() for p in standard_model.parameters())
        print(f"Standard parameters: {standard_params:,}")
        
        # CPU optimization: Apply dynamic quantization
        if device.type == "cpu":
            print("  Applying dynamic quantization for CPU speedup...")
            standard_model = torch.quantization.quantize_dynamic(
                standard_model, {torch.nn.Linear}, dtype=torch.qint8
            )
            print("  ✓ Quantization applied (2-4x speedup expected)")
    
    # Load SileroVAD
    if eval_silero:
        print(f"\nLoading SileroVAD...")
        try:
            silero_model, _ = torch.hub.load(repo_or_dir='snakers4/silero-vad',
                                             model='silero_vad',
                                             force_reload=False,
                                             onnx=False)
            silero_model = silero_model.to(device)
            silero_params = sum(p.numel() for p in silero_model.parameters())
            print(f"SileroVAD parameters: {silero_params:,}")
        except Exception as e:
            print(f"⚠ Warning: Failed to load SileroVAD: {e}")
            print("Continuing without SileroVAD baseline...")
            silero_model = None
            silero_params = 0
            eval_silero = False
    
    # Evaluate based on dataset selection
    if args.dataset == "both":
        # Evaluate on FLEURS
        print("\n" + "="*80)
        print("EVALUATING ON FLEURS DATASET")
        print("="*80)
        
        performer_results_fleurs = None
        standard_results_fleurs = None
        silero_results_fleurs = None
        
        if eval_performer:
            performer_results_fleurs = evaluate_model(
                performer_model, fleurs_pairs, device, "Conformer+Performer", "fleurs", 
                args.batch_size, chunk_seconds=4.0  # Not used for FLEURS
            )
            performer_results_fleurs["parameters"] = performer_params
        
        if eval_standard:
            standard_results_fleurs = evaluate_model(
                standard_model, fleurs_pairs, device, "Standard Conformer", "fleurs", 
                args.batch_size, chunk_seconds=4.0  # Not used for FLEURS
            )
            standard_results_fleurs["parameters"] = standard_params
        
        if eval_silero:
            silero_results_fleurs = evaluate_silero_vad(
                silero_model, fleurs_pairs, device, "SileroVAD", "fleurs", 
                batch_size=args.batch_size  # Same batch size as Conformer models
            )
            silero_results_fleurs["parameters"] = silero_params
        
        # Print comparison (requires at least 2 models)
        if eval_performer and eval_standard:
            print_comparison_table(performer_results_fleurs, standard_results_fleurs, silero_results_fleurs, device)
        elif eval_performer and eval_silero:
            print_comparison_table(performer_results_fleurs, performer_results_fleurs, silero_results_fleurs, device)
        elif eval_standard and eval_silero:
            print_comparison_table(standard_results_fleurs, standard_results_fleurs, silero_results_fleurs, device)
        
        # Evaluate on AVA-Speech
        print("\n" + "="*80)
        print("EVALUATING ON AVA-SPEECH DATASET")
        print("="*80)
        
        performer_results_ava = None
        standard_results_ava = None
        silero_results_ava = None
        
        if eval_performer:
            performer_results_ava = evaluate_model(
                performer_model, ava_pairs, device, "Conformer+Performer", "ava", 
                args.batch_size, chunk_seconds=args.chunk_seconds
            )
            performer_results_ava["parameters"] = performer_params
        
        if eval_standard:
            standard_results_ava = evaluate_model(
                standard_model, ava_pairs, device, "Standard Conformer", "ava", 
                args.batch_size, chunk_seconds=args.chunk_seconds
            )
            standard_results_ava["parameters"] = standard_params
        
        if eval_silero:
            silero_results_ava = evaluate_silero_vad(
                silero_model, ava_pairs, device, "SileroVAD", "ava",
                batch_size=args.batch_size  # Same batch size as Conformer models
            )
            silero_results_ava["parameters"] = silero_params
        
        # Print comparison (requires at least 2 models)
        if eval_performer and eval_standard:
            print_comparison_table(performer_results_ava, standard_results_ava, silero_results_ava, device)
        elif eval_performer and eval_silero:
            print_comparison_table(performer_results_ava, performer_results_ava, silero_results_ava, device)
        elif eval_standard and eval_silero:
            print_comparison_table(standard_results_ava, standard_results_ava, silero_results_ava, device)
        
        # Save both results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save FLEURS results
        if performer_results_fleurs or standard_results_fleurs or silero_results_fleurs:
            save_results(performer_results_fleurs, standard_results_fleurs, 
                        "FLEURS", len(fleurs_pairs), args, timestamp, "_fleurs", silero_results_fleurs)
        
        # Save AVA-Speech results
        if performer_results_ava or standard_results_ava or silero_results_ava:
            save_results(performer_results_ava, standard_results_ava,
                        "AVA-Speech", len(ava_pairs), args, timestamp, "_ava", silero_results_ava)
        
    else:
        # Single dataset evaluation
        performer_results = None
        standard_results = None
        silero_results = None
        
        # Determine chunk_seconds based on dataset type
        chunk_seconds = args.chunk_seconds if dataset_type == "ava" else 4.0
        
        if eval_performer:
            performer_results = evaluate_model(
                performer_model, file_pairs, device, "Conformer+Performer", 
                dataset_type, args.batch_size, chunk_seconds=chunk_seconds
            )
            performer_results["parameters"] = performer_params
        
        if eval_standard:
            standard_results = evaluate_model(
                standard_model, file_pairs, device, "Standard Conformer", 
                dataset_type, args.batch_size, chunk_seconds=chunk_seconds
            )
            standard_results["parameters"] = standard_params
        
        if eval_silero:
            silero_results = evaluate_silero_vad(
                silero_model, file_pairs, device, "SileroVAD", dataset_type,
                batch_size=args.batch_size  # Same batch size as Conformer models
            )
            silero_results["parameters"] = silero_params
        
        # Print comparison (requires at least 2 models)
        if eval_performer and eval_standard:
            print_comparison_table(performer_results, standard_results, silero_results, device)
        elif eval_performer and eval_silero:
            print_comparison_table(performer_results, performer_results, silero_results, device)
        elif eval_standard and eval_silero:
            print_comparison_table(standard_results, standard_results, silero_results, device)
        
        # Save results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if performer_results or standard_results or silero_results:
            save_results(performer_results, standard_results, dataset_name, 
                        len(file_pairs), args, timestamp, silero_results=silero_results)
    
    print(f"\n{'='*80}")
    print("✅ Ablation study complete!")
    print(f"{'='*80}\n")


def save_results(performer_results: Dict, standard_results: Dict, 
                dataset_name: str, num_files: int, args, timestamp: str, 
                suffix: str = "", silero_results: Dict = None):
    """Save results to JSON, CSV, and LaTeX files."""
    has_silero = silero_results is not None
    has_performer = performer_results is not None
    has_standard = standard_results is not None
    
    # JSON output
    results_json = {
        "timestamp": timestamp,
        "dataset": dataset_name,
        "files_evaluated": num_files,
    }
    if has_performer:
        results_json["performer"] = performer_results
    if has_standard:
        results_json["standard"] = standard_results
    if has_silero:
        results_json["silero"] = silero_results
    
    json_path = args.output_dir / f"ablation_results{suffix}_{timestamp}.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"💾 Saved JSON results: {json_path}")
    
    # CSV output (for easy plotting and analysis)
    csv_data = []
    models = []
    if has_performer:
        models.append(("Performer", performer_results))
    if has_standard:
        models.append(("Standard", standard_results))
    if has_silero:
        models.append(("SileroVAD", silero_results))
    
    for model_name, results in models:
        csv_data.append({
            "model": model_name,
            "parameters": results["parameters"],
            "files_processed": results["files_processed"],
            "total_frames": results["total_frames"],
            
            # Classification metrics
            "accuracy": results["accuracy"],
            "precision": results["precision"],
            "recall": results["recall"],
            "f1": results["f1"],
            "auroc": results["auroc"],
            "eer": results["eer"],
            
            # Speed metrics
            "feature_time_ms": results["avg_feature_time_ms"],
            "inference_time_ms": results["avg_inference_time_ms"],
            "total_time_per_file_ms": results["avg_feature_time_ms"] + results["avg_inference_time_ms"],
            "frames_per_second": results["frames_per_second"],
            "real_time_factor": results["real_time_factor"],
            
            # Memory
            "peak_memory_mb": results["peak_memory_mb"],
        })
    
    csv_path = args.output_dir / f"ablation_comparison{suffix}_{timestamp}.csv"
    df = pd.DataFrame(csv_data)
    df.to_csv(csv_path, index=False)
    print(f"💾 Saved CSV comparison: {csv_path}")
    
    # Also save detailed per-model results
    detail_models = []
    if has_performer:
        detail_models.append(("performer", performer_results))
    if has_standard:
        detail_models.append(("standard", standard_results))
    if has_silero:
        detail_models.append(("silero", silero_results))
    
    for model_name, results in detail_models:
        detail_path = args.output_dir / f"{model_name}_detailed{suffix}_{timestamp}.csv"
        detail_df = pd.DataFrame([results])
        detail_df.to_csv(detail_path, index=False)
    print(f"💾 Saved detailed per-model CSVs")
    
    # LaTeX table (for paper)
    latex_path = args.output_dir / f"ablation_table{suffix}_{timestamp}.tex"
    with open(latex_path, "w") as f:
        f.write("\\begin{table}[htbp]\n")
        f.write("\\centering\n")
        
        # Build caption based on which models are present
        model_names = []
        if has_performer:
            model_names.append("Conformer+Performer")
        if has_standard:
            model_names.append("Standard Conformer")
        if has_silero:
            model_names.append("SileroVAD")
        caption = f"\\caption{{Ablation Study: {' vs '.join(model_names)} on {dataset_name}}}\n"
        f.write(caption)
        
        f.write("\\label{tab:ablation}\n")
        
        # Determine number of columns
        num_cols = sum([has_performer, has_standard, has_silero])
        col_spec = "l" + "c" * num_cols
        f.write(f"\\begin{{tabular}}{{{col_spec}}}\n")
        f.write("\\toprule\n")
        
        # Header row
        header = "Metric"
        if has_performer:
            header += " & Performer"
        if has_standard:
            header += " & Standard"
        if has_silero:
            header += " & SileroVAD"
        header += " \\\\\n"
        f.write(header)
        f.write("\\midrule\n")
        
        # Accuracy metrics
        f.write("\\textbf{Accuracy Metrics} \\\\\n")
        
        for metric_name, metric_key in [("AUROC", "auroc"), ("F1 Score", "f1"), ("EER", "eer")]:
            row = metric_name
            if has_performer:
                row += f" & {performer_results[metric_key]:.4f}"
            if has_standard:
                row += f" & {standard_results[metric_key]:.4f}"
            if has_silero:
                row += f" & {silero_results[metric_key]:.4f}"
            row += " \\\\\n"
            f.write(row)
        
        f.write("\\midrule\n")
        
        # Speed metrics
        f.write("\\textbf{Speed Metrics} \\\\\n")
        
        for metric_name, metric_key in [("Inference (ms)", "avg_inference_time_ms"), 
                                         ("FPS", "frames_per_second"), 
                                         ("RTF", "real_time_factor")]:
            row = metric_name
            if has_performer:
                val = performer_results[metric_key]
                row += f" & {val:.2f}" if metric_name == "Inference (ms)" else f" & {val:.1f}" if metric_name == "FPS" else f" & {val:.3f}"
            if has_standard:
                val = standard_results[metric_key]
                row += f" & {val:.2f}" if metric_name == "Inference (ms)" else f" & {val:.1f}" if metric_name == "FPS" else f" & {val:.3f}"
            if has_silero:
                val = silero_results[metric_key]
                row += f" & {val:.2f}" if metric_name == "Inference (ms)" else f" & {val:.1f}" if metric_name == "FPS" else f" & {val:.3f}"
            row += " \\\\\n"
            f.write(row)
        
        f.write("\\midrule\n")
        
        # Memory
        f.write("\\textbf{Resources} \\\\\n")
        
        row = "Memory (MB)"
        if has_performer:
            row += f" & {performer_results['peak_memory_mb']:.1f}"
        if has_standard:
            row += f" & {standard_results['peak_memory_mb']:.1f}"
        if has_silero:
            row += f" & {silero_results['peak_memory_mb']:.1f}"
        row += " \\\\\n"
        f.write(row)
        
        row = "Parameters"
        if has_performer:
            row += f" & {performer_results['parameters']:,}"
        if has_standard:
            row += f" & {standard_results['parameters']:,}"
        if has_silero:
            row += f" & {silero_results['parameters']:,}"
        row += " \\\\\n"
        f.write(row)
        
        row = "Complexity"
        if has_performer:
            row += " & O(n)"
        if has_standard:
            row += " & O(n$^2$)"
        if has_silero:
            row += " & O(n) RNN"
        row += " \\\\\n"
        f.write(row)
        
        f.write("\\bottomrule\n")
        f.write("\\end{tabular}\n")
        f.write("\\end{table}\n")
    
    print(f"📄 Saved LaTeX table: {latex_path}")


if __name__ == "__main__":
    main()