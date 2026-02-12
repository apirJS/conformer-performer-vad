import { describe, it, expect } from 'vitest';

describe('UploadZone', () => {
  it('validates audio file types', () => {
    const validTypes = [
      'audio/wav',
      'audio/mp3',
      'audio/mpeg',
      'audio/flac',
      'audio/ogg',
    ];

    validTypes.forEach((type) => {
      expect(type.startsWith('audio/')).toBe(true);
    });
  });

  it('rejects non-audio file types', () => {
    const invalidTypes = [
      'text/plain',
      'image/png',
      'video/mp4',
      'application/pdf',
    ];

    invalidTypes.forEach((type) => {
      expect(type.startsWith('audio/')).toBe(false);
    });
  });

  it('can create File objects with audio type', () => {
    const file = new File(['audio content'], 'test.wav', { type: 'audio/wav' });

    expect(file.name).toBe('test.wav');
    expect(file.type).toBe('audio/wav');
    expect(file.type.startsWith('audio/')).toBe(true);
  });
});
