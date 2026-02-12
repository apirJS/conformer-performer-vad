<script lang="ts">
  import UploadZone from '$lib/components/UploadZone.svelte';
  import WaveformPlayer from '$lib/components/WaveformPlayer.svelte';
  import SettingsPanel from '$lib/components/SettingsPanel.svelte';
  import SegmentList from '$lib/components/SegmentList.svelte';
  import StreamingPanel from '$lib/components/StreamingPanel.svelte';
  import DownloadPanel from '$lib/components/DownloadPanel.svelte';
  import AppHeader from '$lib/components/AppHeader.svelte';
  import TabNav from '$lib/components/TabNav.svelte';
  import StatsBar from '$lib/components/StatsBar.svelte';
  import EmptyState from '$lib/components/EmptyState.svelte';
  import ErrorAlert from '$lib/components/ErrorAlert.svelte';
  import { detectSpeech, getHealth, switchDevice, switchModel } from '$lib/api';
  import {
    DEFAULT_CONFIG,
    type DetectionConfig,
    type SpeechSegment,
  } from '$lib/types';
  import { Play, Loader2 } from 'lucide-svelte';
  import { onMount } from 'svelte';

  let audioFile = $state<File | null>(null);
  let audioUrl = $state<string | null>(null);
  let segments = $state<SpeechSegment[]>([]);
  let config = $state<DetectionConfig>({ ...DEFAULT_CONFIG });
  let isProcessing = $state(false);
  let error = $state<string | null>(null);
  let duration = $state(0);
  let speechRatio = $state(0);
  let taskId = $state<string | null>(null);
  let hasChunks = $state(false);
  let chunkPaths = $state<string[]>([]);
  let saveChunks = $state(false);
  let hasDetected = $state(false);
  let inferenceTimeMs = $state<number | undefined>(undefined);
  let gpuMemoryMb = $state<number | undefined>(undefined);

  let serverOnline = $state(false);
  let serverDevice = $state('');
  let serverModel = $state('');
  let serverModelParams = $state(0);

  let isSwitchingDevice = $state(false);
  let isSwitchingModel = $state(false);
  let activeTab = $state<'file' | 'stream'>('file');

  const tabs = [
    { id: 'file', label: 'File Upload' },
    { id: 'stream', label: 'Realtime Demo' },
  ];

  onMount(() => {
    checkServerHealth();
    const interval = setInterval(checkServerHealth, 10000);
    return () => clearInterval(interval);
  });

  async function checkServerHealth() {
    try {
      const health = await getHealth();
      serverOnline = health.status === 'healthy' && health.model_loaded;
      serverDevice = health.device;
      serverModel = health.model_name;
      serverModelParams = health.model_params;
    } catch {
      serverOnline = false;
      serverDevice = '';
      serverModel = '';
      serverModelParams = 0;
    }
  }

  async function handleDeviceSwitch() {
    if (isSwitchingDevice || !serverOnline) return;

    const target = serverDevice === 'cuda' ? 'cpu' : 'cuda';
    isSwitchingDevice = true;
    error = null;

    try {
      const response = await switchDevice(target);
      serverDevice = response.device;
      serverOnline = response.status === 'healthy';
    } catch (e) {
      console.error('Failed to switch device:', e);
      const msg = e instanceof Error ? e.message : 'Failed to switch device';
      error = msg;
      alert(msg);
    } finally {
      isSwitchingDevice = false;
    }
  }

  async function handleModelSwitch(model: 'small' | 'full') {
    if (isSwitchingModel || !serverOnline) return;

    isSwitchingModel = true;
    error = null;

    try {
      const response = await switchModel(model);
      serverModel = response.model_name;
      serverModelParams = response.model_params;
      serverOnline = response.status === 'healthy';
    } catch (e) {
      console.error('Failed to switch model:', e);
      const msg = e instanceof Error ? e.message : 'Failed to switch model';
      error = msg;
      alert(msg);
    } finally {
      isSwitchingModel = false;
    }
  }

  function handleFileSelect(file: File) {
    if (audioUrl) {
      URL.revokeObjectURL(audioUrl);
    }

    audioFile = file;
    audioUrl = URL.createObjectURL(file);
    segments = [];
    error = null;
    taskId = null;
    hasChunks = false;
    chunkPaths = [];
    duration = 0;
    speechRatio = 0;
    hasDetected = false;
  }

  async function runDetection() {
    if (!audioFile || !serverOnline) return;

    isProcessing = true;
    error = null;

    try {
      const result = await detectSpeech(audioFile, config, saveChunks);

      taskId = result.task_id;

      if (result.results.length > 0) {
        const fileResult = result.results[0];
        segments = fileResult.segments;
        duration = fileResult.duration;
        speechRatio = fileResult.speech_ratio;
        chunkPaths = fileResult.chunk_paths || [];
        hasChunks = chunkPaths.length > 0;
        hasDetected = true;
        inferenceTimeMs = fileResult.inference_time_ms;
        gpuMemoryMb = result.gpu_memory_mb;
      }
    } catch (e) {
      error = e instanceof Error ? e.message : 'Detection failed';
      segments = [];
    } finally {
      isProcessing = false;
    }
  }

  function handleConfigChange(newConfig: DetectionConfig) {
    config = newConfig;
  }

  function handleWaveformReady(dur: number) {
    if (!duration) duration = dur;
  }
</script>

<svelte:head>
  <title>VAD - Voice Activity Detection</title>
</svelte:head>

<div class="min-h-screen p-6 lg:p-8">
  <div class="max-w-6xl mx-auto space-y-8">
    <!-- Header -->
    <AppHeader
      {serverOnline}
      {serverDevice}
      {serverModel}
      {serverModelParams}
      {isSwitchingDevice}
      {isSwitchingModel}
      onDeviceSwitch={handleDeviceSwitch}
      onModelSwitch={handleModelSwitch}
    />

    <!-- Tabs -->
    <TabNav
      {tabs}
      {activeTab}
      onTabChange={(id) => (activeTab = id as 'file' | 'stream')}
    />

    <!-- File Upload Tab -->
    {#if activeTab === 'file'}
      <div class="grid lg:grid-cols-3 gap-6">
        <!-- Left column: Upload + Settings -->
        <div class="space-y-6">
          <UploadZone onFileSelect={handleFileSelect} disabled={isProcessing} />

          <!-- Settings Panel - Always visible -->
          <div
            class="p-4 bg-slate-800/50 rounded-xl border border-slate-700 space-y-4"
          >
            <SettingsPanel
              {config}
              onConfigChange={handleConfigChange}
              disabled={isProcessing}
            />

            <!-- Save chunks toggle -->
            <div
              class="flex items-center justify-between pt-4 border-t border-slate-700"
            >
              <label for="save-chunks" class="text-sm text-slate-400"
                >Save audio chunks</label
              >
              <input
                id="save-chunks"
                type="checkbox"
                bind:checked={saveChunks}
                disabled={isProcessing}
                class="w-4 h-4 rounded border-slate-600 bg-slate-700 text-cyan-500 focus:ring-cyan-500"
              />
            </div>

            <!-- Run Detection Button -->
            <button
              onclick={runDetection}
              disabled={!audioFile || !serverOnline || isProcessing}
              class="w-full flex items-center justify-center gap-2 px-4 py-3 bg-cyan-600 hover:bg-cyan-500 disabled:bg-slate-700 disabled:text-slate-500 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-colors"
            >
              {#if isProcessing}
                <Loader2 size={18} class="animate-spin" />
                Processing...
              {:else}
                <Play size={18} />
                Run Detection
              {/if}
            </button>
          </div>

          <!-- Downloads -->
          {#if taskId}
            <div class="p-4 bg-slate-800/50 rounded-xl border border-slate-700">
              <DownloadPanel {taskId} {hasChunks} {segments} {chunkPaths} />
            </div>
          {/if}
        </div>

        <!-- Right column: Waveform + Results -->
        <div class="lg:col-span-2 space-y-6">
          {#if audioUrl}
            <!-- Waveform -->
            <div class="p-4 bg-slate-800/50 rounded-xl border border-slate-700">
              <WaveformPlayer
                {audioUrl}
                {segments}
                onReady={handleWaveformReady}
              />
            </div>

            <!-- Stats bar -->
            <StatsBar
              fileName={audioFile?.name}
              {duration}
              {speechRatio}
              segmentCount={segments.length}
              {isProcessing}
              {inferenceTimeMs}
              {gpuMemoryMb}
            />

            <!-- Segment list -->
            {#if hasDetected}
              <div
                class="p-4 bg-slate-800/50 rounded-xl border border-slate-700"
              >
                <SegmentList {segments} />
              </div>
            {:else}
              <div
                class="p-4 bg-slate-800/30 rounded-xl border border-dashed border-slate-700 text-center"
              >
                <p class="text-slate-500 text-sm">
                  Configure settings above and click <strong
                    class="text-cyan-400">Run Detection</strong
                  > to analyze audio
                </p>
              </div>
            {/if}
          {:else}
            <!-- Empty state -->
            <EmptyState />
          {/if}

          <!-- Error message -->
          {#if error}
            <ErrorAlert message={error} />
          {/if}
        </div>
      </div>
    {/if}

    <!-- Streaming Tab -->
    {#if activeTab === 'stream'}
      <div class="grid lg:grid-cols-3 gap-6">
        <div class="space-y-6">
          <div class="p-4 bg-slate-800/50 rounded-xl border border-slate-700">
            <SettingsPanel
              {config}
              onConfigChange={(c) => (config = c)}
              disabled={false}
            />
          </div>
        </div>

        <div class="lg:col-span-2">
          <div class="p-6 bg-slate-800/50 rounded-xl border border-slate-700">
            <StreamingPanel {config} />
          </div>
        </div>
      </div>
    {/if}
  </div>
</div>
