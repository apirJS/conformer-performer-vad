/**
 * Detected speech segment with start and end timestamps
 */
export interface SpeechSegment {
  start: number;
  end: number;
  probability?: number;
}

/**
 * Detection configuration parameters
 */
export interface DetectionConfig {
  threshold: number;
  min_speech_duration_ms: number;
  min_silence_duration_ms: number;
  speech_pad_ms: number;
}

/**
 * Result for a single file
 */
export interface FileResult {
  filename: string;
  duration: number;
  segments: SpeechSegment[];
  speech_ratio: number;
  inference_time_ms?: number;
  chunk_paths?: string[];
}

/**
 * Full detection response from API
 */
export interface DetectionResponse {
  task_id: string;
  config: DetectionConfig;
  results: FileResult[];
  gpu_memory_mb?: number;
}

/**
 * Health check response
 */
export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string;
  model_name: string;
  model_params: number;
}

/**
 * Server configuration response
 */
export interface ServerConfig {
  threshold: number;
  min_speech_duration_ms: number;
  min_silence_duration_ms: number;
  speech_pad_ms: number;
  device: string;
  model_path: string;
  sample_rate: number;
}

/**
 * Streaming VAD result
 */
export interface StreamResult {
  is_speech: boolean;
  probability: number;
  timestamp: number;
}

/**
 * Application state
 */
export interface AppState {
  audioFile: File | null;
  audioUrl: string | null;
  segments: SpeechSegment[];
  config: DetectionConfig;
  isProcessing: boolean;
  error: string | null;
  duration: number;
  speechRatio: number;
  taskId: string | null;
}

/**
 * Default detection configuration
 */
export const DEFAULT_CONFIG: DetectionConfig = {
  threshold: 0.3,
  min_speech_duration_ms: 250,
  min_silence_duration_ms: 100,
  speech_pad_ms: 30,
};
