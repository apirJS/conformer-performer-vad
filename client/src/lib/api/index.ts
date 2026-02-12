// Re-export all API modules for backwards compatibility
export { API_BASE, WS_BASE } from './constants';
export {
  detectSpeech,
  getHealth,
  getConfig,
  switchDevice,
  switchModel,
  getDownloadCsvUrl,
  getDownloadJsonUrl,
  getDownloadZipUrl,
  getDownloadMergedUrl,
} from './rest';
export { StreamingVAD } from './streaming';
