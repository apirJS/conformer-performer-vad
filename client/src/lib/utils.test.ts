import { describe, it, expect } from 'vitest';
import { formatTime, formatDuration, formatPercent, cn, clamp } from './utils';

describe('formatTime', () => {
  it('formats zero seconds correctly', () => {
    expect(formatTime(0)).toBe('00:00.000');
  });

  it('formats seconds with milliseconds', () => {
    expect(formatTime(5.123)).toBe('00:05.123');
  });

  it('formats minutes and seconds', () => {
    expect(formatTime(65.5)).toBe('01:05.500');
  });

  it('handles large durations', () => {
    // 3665.999 seconds = 61 minutes 5 seconds 999 ms
    const result = formatTime(3665.999);
    expect(result).toMatch(/^\d{2}:\d{2}\.\d{3}$/);
  });

  it('handles negative values', () => {
    expect(formatTime(-5)).toBe('00:00.000');
  });

  it('handles NaN', () => {
    expect(formatTime(NaN)).toBe('00:00.000');
  });

  it('handles Infinity', () => {
    expect(formatTime(Infinity)).toBe('00:00.000');
  });
});

describe('formatDuration', () => {
  it('formats seconds', () => {
    expect(formatDuration(30)).toBe('30.0s');
  });

  it('formats minutes and seconds', () => {
    expect(formatDuration(90)).toBe('1m 30s');
  });

  it('handles zero', () => {
    expect(formatDuration(0)).toBe('0.0s');
  });

  it('handles negative values', () => {
    expect(formatDuration(-10)).toBe('0s');
  });
});

describe('formatPercent', () => {
  it('formats zero', () => {
    expect(formatPercent(0)).toBe('0.0%');
  });

  it('formats full percentage', () => {
    expect(formatPercent(1)).toBe('100.0%');
  });

  it('formats partial percentage', () => {
    expect(formatPercent(0.456)).toBe('45.6%');
  });
});

describe('cn', () => {
  it('merges class names', () => {
    expect(cn('foo', 'bar')).toBe('foo bar');
  });

  it('filters false values', () => {
    expect(cn('foo', false, 'bar')).toBe('foo bar');
  });

  it('filters undefined values', () => {
    expect(cn('foo', undefined, 'bar')).toBe('foo bar');
  });

  it('filters null values', () => {
    expect(cn('foo', null, 'bar')).toBe('foo bar');
  });

  it('handles empty input', () => {
    expect(cn()).toBe('');
  });
});

describe('clamp', () => {
  it('clamps value above max', () => {
    expect(clamp(150, 0, 100)).toBe(100);
  });

  it('clamps value below min', () => {
    expect(clamp(-10, 0, 100)).toBe(0);
  });

  it('returns value within range', () => {
    expect(clamp(50, 0, 100)).toBe(50);
  });

  it('handles equal min and max', () => {
    expect(clamp(50, 25, 25)).toBe(25);
  });
});
