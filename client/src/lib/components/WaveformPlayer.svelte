<script lang="ts">
  import { onMount } from 'svelte';
  import WaveSurfer from 'wavesurfer.js';
  import RegionsPlugin from 'wavesurfer.js/dist/plugins/regions.esm.js';
  import {
    Play,
    Pause,
    RotateCcw,
    ZoomIn,
    ZoomOut,
    Maximize2,
  } from 'lucide-svelte';
  import type { SpeechSegment } from '$lib/types';
  import { formatTime } from '$lib/utils';

  interface Props {
    audioUrl: string;
    segments: SpeechSegment[];
    onReady?: (duration: number) => void;
  }

  let { audioUrl, segments, onReady }: Props = $props();

  let container: HTMLDivElement;
  let scrollContainer: HTMLDivElement;
  let wavesurfer: WaveSurfer | null = null;
  let regionsPlugin: RegionsPlugin | null = null;

  let isPlaying = $state(false);
  let currentTime = $state(0);
  let duration = $state(0);
  let isReady = $state(false);

  // Zoom state
  let zoom = $state(1); // 1 = fit to container, higher = zoomed in
  const MIN_ZOOM = 1;
  const MAX_ZOOM = 100;
  const ZOOM_STEP = 1.5;

  // Track the currently loaded URL to detect changes
  let loadedUrl = $state<string | null>(null);

  function initWaveSurfer() {
    // Destroy existing instance
    if (wavesurfer) {
      wavesurfer.destroy();
      wavesurfer = null;
    }

    // Reset state
    isPlaying = false;
    currentTime = 0;
    duration = 0;
    isReady = false;
    zoom = 1;

    if (!container || !audioUrl) return;

    regionsPlugin = RegionsPlugin.create();

    wavesurfer = WaveSurfer.create({
      container,
      waveColor: '#06b6d4',
      progressColor: '#22d3ee',
      cursorColor: '#f8fafc',
      cursorWidth: 2,
      barWidth: 2,
      barGap: 1,
      barRadius: 2,
      height: 128,
      normalize: true,
      minPxPerSec: 1, // Will be updated by zoom
      plugins: [regionsPlugin],
    });

    wavesurfer.on('ready', () => {
      duration = wavesurfer!.getDuration();
      isReady = true;
      loadedUrl = audioUrl;
      onReady?.(duration);
      updateRegions();
      applyZoom();
    });

    wavesurfer.on('audioprocess', () => {
      currentTime = wavesurfer!.getCurrentTime();
    });

    wavesurfer.on('seeking', () => {
      currentTime = wavesurfer!.getCurrentTime();
    });

    wavesurfer.on('play', () => {
      isPlaying = true;
    });

    wavesurfer.on('pause', () => {
      isPlaying = false;
    });

    wavesurfer.on('finish', () => {
      isPlaying = false;
    });

    wavesurfer.load(audioUrl);
  }

  onMount(() => {
    initWaveSurfer();

    return () => {
      wavesurfer?.destroy();
    };
  });

  // Watch for audioUrl changes and reload
  $effect(() => {
    if (audioUrl && container && audioUrl !== loadedUrl) {
      initWaveSurfer();
    }
  });

  function updateRegions() {
    if (!regionsPlugin) return;

    regionsPlugin.clearRegions();

    segments.forEach((segment, i) => {
      regionsPlugin!.addRegion({
        start: segment.start,
        end: segment.end,
        color: 'rgba(244, 63, 94, 0.3)',
        drag: false,
        resize: false,
      });
    });
  }

  // Update regions when segments change
  $effect(() => {
    if (segments && regionsPlugin && isReady) {
      updateRegions();
    }
  });

  function applyZoom() {
    if (!wavesurfer || !isReady || !scrollContainer) return;

    // Calculate pixels per second based on container width and zoom level
    const containerWidth = scrollContainer.clientWidth - 32; // Account for padding
    const pxPerSec = (containerWidth / duration) * zoom;

    wavesurfer.zoom(pxPerSec);
  }

  // Apply zoom when zoom level changes
  $effect(() => {
    if (zoom && isReady) {
      applyZoom();
    }
  });

  function zoomIn() {
    zoom = Math.min(MAX_ZOOM, zoom * ZOOM_STEP);
  }

  function zoomOut() {
    zoom = Math.max(MIN_ZOOM, zoom / ZOOM_STEP);
  }

  function resetZoom() {
    zoom = 1;
  }

  function togglePlay() {
    wavesurfer?.playPause();
  }

  function restart() {
    wavesurfer?.seekTo(0);
    wavesurfer?.play();
  }

  // Handle scroll position to follow playhead when playing
  $effect(() => {
    if (isPlaying && scrollContainer && wavesurfer && zoom > 1) {
      const containerWidth = scrollContainer.clientWidth;
      const waveformWidth = scrollContainer.scrollWidth;
      const progress = currentTime / duration;
      const targetScroll = progress * waveformWidth - containerWidth / 2;

      // Smooth scroll to keep playhead centered
      scrollContainer.scrollLeft = Math.max(
        0,
        Math.min(targetScroll, waveformWidth - containerWidth)
      );
    }
  });
</script>

<div class="space-y-3">
  <!-- Waveform container with horizontal scroll -->
  <div
    bind:this={scrollContainer}
    class="relative bg-slate-800/50 rounded-lg border border-slate-700 overflow-x-auto"
    style="scrollbar-width: thin; scrollbar-color: #475569 #1e293b;"
  >
    <div
      bind:this={container}
      class="p-4 min-w-full"
      style="width: {zoom > 1 ? `${zoom * 100}%` : '100%'}"
    ></div>
  </div>

  <!-- Zoom indicator (only show when zoomed) -->
  {#if zoom > 1}
    <div class="flex items-center justify-center">
      <span class="text-xs text-slate-500 bg-slate-800 px-2 py-0.5 rounded">
        Zoom: {zoom.toFixed(1)}x — Scroll horizontally to navigate
      </span>
    </div>
  {/if}

  <!-- Controls -->
  <div class="flex items-center justify-between">
    <div class="flex items-center gap-2">
      <!-- Play/Pause -->
      <button
        onclick={togglePlay}
        class="p-3 bg-cyan-600 hover:bg-cyan-500 rounded-full text-white transition-colors"
        aria-label={isPlaying ? 'Pause' : 'Play'}
      >
        {#if isPlaying}
          <Pause size={20} />
        {:else}
          <Play size={20} class="ml-0.5" />
        {/if}
      </button>

      <!-- Restart -->
      <button
        onclick={restart}
        class="p-2 bg-slate-700 hover:bg-slate-600 rounded-full text-slate-300 transition-colors"
        aria-label="Restart"
      >
        <RotateCcw size={16} />
      </button>

      <!-- Zoom controls -->
      <div class="flex items-center gap-1 ml-2 border-l border-slate-700 pl-2">
        <button
          onclick={zoomOut}
          disabled={zoom <= MIN_ZOOM}
          class="p-1.5 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 disabled:cursor-not-allowed rounded text-slate-300 transition-colors"
          aria-label="Zoom out"
        >
          <ZoomOut size={16} />
        </button>

        <button
          onclick={resetZoom}
          disabled={zoom === 1}
          class="p-1.5 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 disabled:cursor-not-allowed rounded text-slate-300 transition-colors"
          aria-label="Reset zoom"
          title="Fit to view"
        >
          <Maximize2 size={16} />
        </button>

        <button
          onclick={zoomIn}
          disabled={zoom >= MAX_ZOOM}
          class="p-1.5 bg-slate-700 hover:bg-slate-600 disabled:opacity-40 disabled:cursor-not-allowed rounded text-slate-300 transition-colors"
          aria-label="Zoom in"
        >
          <ZoomIn size={16} />
        </button>
      </div>
    </div>

    <!-- Time display -->
    <div class="font-mono text-sm text-slate-400">
      <span class="text-cyan-400">{formatTime(currentTime)}</span>
      <span class="mx-1">/</span>
      <span>{formatTime(duration)}</span>
    </div>
  </div>
</div>

<style>
  /* Custom scrollbar styling */
  :global(.overflow-x-auto::-webkit-scrollbar) {
    height: 8px;
  }

  :global(.overflow-x-auto::-webkit-scrollbar-track) {
    background: #1e293b;
    border-radius: 4px;
  }

  :global(.overflow-x-auto::-webkit-scrollbar-thumb) {
    background: #475569;
    border-radius: 4px;
  }

  :global(.overflow-x-auto::-webkit-scrollbar-thumb:hover) {
    background: #64748b;
  }
</style>
