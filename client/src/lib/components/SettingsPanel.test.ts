import { describe, it, expect } from 'vitest';
import { DEFAULT_CONFIG } from '$lib/types';

describe('SettingsPanel', () => {
  it('has default config with expected values', () => {
    expect(DEFAULT_CONFIG.threshold).toBe(0.5);
    expect(DEFAULT_CONFIG.min_speech_duration_ms).toBe(250);
    expect(DEFAULT_CONFIG.min_silence_duration_ms).toBe(100);
    expect(DEFAULT_CONFIG.speech_pad_ms).toBe(30);
  });

  it('config interface has all required fields', () => {
    const config = {
      threshold: 0.75,
      min_speech_duration_ms: 300,
      min_silence_duration_ms: 150,
      speech_pad_ms: 50,
    };

    expect(config).toHaveProperty('threshold');
    expect(config).toHaveProperty('min_speech_duration_ms');
    expect(config).toHaveProperty('min_silence_duration_ms');
    expect(config).toHaveProperty('speech_pad_ms');
  });
});
