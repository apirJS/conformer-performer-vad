import { WS_BASE } from './constants';
import type { DetectionConfig, StreamResult } from '../types';

/**
 * WebSocket streaming VAD client
 */
export class StreamingVAD {
  private ws: WebSocket | null = null;
  private onResult: ((result: StreamResult) => void) | null = null;
  private onStatus: ((message: string) => void) | null = null;
  private onError: ((error: string) => void) | null = null;
  private onConnect: (() => void) | null = null;
  private onDisconnect: (() => void) | null = null;

  constructor() {}

  /**
   * Connect to the WebSocket server
   */
  connect(): Promise<void> {
    return new Promise((resolve, reject) => {
      try {
        this.ws = new WebSocket(`${WS_BASE}/stream`);

        this.ws.onopen = () => {
          this.onConnect?.();
          resolve();
        };

        this.ws.onmessage = (event) => {
          try {
            const data = JSON.parse(event.data);

            if (data.type === 'result') {
              this.onResult?.({
                is_speech: data.is_speech,
                probability: data.probability,
                timestamp: data.timestamp,
              });
            } else if (data.type === 'status') {
              this.onStatus?.(data.message);
            } else if (data.type === 'error') {
              this.onError?.(data.message);
            }
          } catch (e) {
            console.error('Failed to parse WebSocket message:', e);
          }
        };

        this.ws.onerror = (error) => {
          this.onError?.('WebSocket error');
          reject(error);
        };

        this.ws.onclose = () => {
          this.onDisconnect?.();
        };
      } catch (error) {
        reject(error);
      }
    });
  }

  /**
   * Disconnect from the WebSocket server
   */
  disconnect() {
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  /**
   * Check if connected
   */
  get isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }

  /**
   * Send audio data (16-bit PCM)
   */
  sendAudio(audioData: Int16Array) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(audioData.buffer);
    }
  }

  /**
   * Update VAD configuration
   */
  updateConfig(config: Partial<DetectionConfig>) {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(
        JSON.stringify({
          action: 'config',
          ...config,
        })
      );
    }
  }

  /**
   * Reset the stream buffer
   */
  reset() {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ action: 'reset' }));
    }
  }

  /**
   * Send ping
   */
  ping() {
    if (this.ws?.readyState === WebSocket.OPEN) {
      this.ws.send(JSON.stringify({ action: 'ping' }));
    }
  }

  /**
   * Set event handlers
   */
  on(event: 'result', handler: (data: StreamResult) => void): void;
  on(event: 'status', handler: (message: string) => void): void;
  on(event: 'error', handler: (error: string) => void): void;
  on(event: 'connect', handler: () => void): void;
  on(event: 'disconnect', handler: () => void): void;
  on(
    event: 'result' | 'status' | 'error' | 'connect' | 'disconnect',
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    handler: (...args: any[]) => void
  ) {
    switch (event) {
      case 'result':
        this.onResult = handler as (result: StreamResult) => void;
        break;
      case 'status':
        this.onStatus = handler as (message: string) => void;
        break;
      case 'error':
        this.onError = handler as (error: string) => void;
        break;
      case 'connect':
        this.onConnect = handler as () => void;
        break;
      case 'disconnect':
        this.onDisconnect = handler as () => void;
        break;
    }
  }
}
