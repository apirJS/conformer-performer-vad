import { API_BASE } from './constants';
import type {
  DetectionConfig,
  DetectionResponse,
  HealthResponse,
  ServerConfig,
} from '../types';

/**
 * Detect speech in an audio file
 */
export async function detectSpeech(
  file: File,
  config: Partial<DetectionConfig> = {},
  saveChunks = false
): Promise<DetectionResponse> {
  const formData = new FormData();
  formData.append('files', file);

  const params = new URLSearchParams();
  params.append('save_chunks', saveChunks.toString());

  if (config.threshold !== undefined) {
    params.append('threshold', config.threshold.toString());
  }
  if (config.min_speech_duration_ms !== undefined) {
    params.append(
      'min_speech_duration_ms',
      config.min_speech_duration_ms.toString()
    );
  }
  if (config.min_silence_duration_ms !== undefined) {
    params.append(
      'min_silence_duration_ms',
      config.min_silence_duration_ms.toString()
    );
  }
  if (config.speech_pad_ms !== undefined) {
    params.append('speech_pad_ms', config.speech_pad_ms.toString());
  }

  const response = await fetch(`${API_BASE}/detect?${params}`, {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    const error = await response.text();
    throw new Error(`Detection failed: ${error}`);
  }

  return response.json();
}

/**
 * Get server health status
 */
export async function getHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/health`);

  if (!response.ok) {
    throw new Error('Server is not responding');
  }

  return response.json();
}

/**
 * Get server configuration
 */
export async function getConfig(): Promise<ServerConfig> {
  const response = await fetch(`${API_BASE}/config`);

  if (!response.ok) {
    throw new Error('Failed to get config');
  }

  return response.json();
}

/**
 * Switch server computation device (CPU/CUDA)
 */
export async function switchDevice(
  device: 'cpu' | 'cuda'
): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/switch-device`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ device }),
  });

  if (!response.ok) {
    const error = await response
      .json()
      .catch(() => ({ detail: 'Failed to switch device' }));
    throw new Error(error.detail || 'Failed to switch device');
  }

  return response.json();
}

/**
 * Switch VAD model (small/full)
 */
export async function switchModel(
  model: 'small' | 'full'
): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE}/switch-model`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ model }),
  });

  if (!response.ok) {
    const error = await response
      .json()
      .catch(() => ({ detail: 'Failed to switch model' }));
    throw new Error(error.detail || 'Failed to switch model');
  }

  return response.json();
}

/**
 * Download detection results as CSV
 */
export function getDownloadCsvUrl(taskId: string): string {
  return `${API_BASE}/download/csv/${taskId}`;
}

/**
 * Download detection results as JSON
 */
export function getDownloadJsonUrl(taskId: string): string {
  return `${API_BASE}/download/json/${taskId}`;
}

/**
 * Download audio chunks as ZIP
 */
export function getDownloadZipUrl(taskId: string): string {
  return `${API_BASE}/download/zip/${taskId}`;
}

/**
 * Download merged audio for a file
 */
export function getDownloadMergedUrl(taskId: string, fileIndex = 0): string {
  return `${API_BASE}/download/merged/${taskId}?file_index=${fileIndex}`;
}
