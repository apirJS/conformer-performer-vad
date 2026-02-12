<script lang="ts">
  import {
    Download,
    FileJson,
    FileSpreadsheet,
    FileArchive,
    Music,
    ChevronDown,
    ChevronUp,
  } from 'lucide-svelte';
  import {
    getDownloadCsvUrl,
    getDownloadJsonUrl,
    getDownloadZipUrl,
    getDownloadMergedUrl,
  } from '$lib/api';
  import type { SpeechSegment } from '$lib/types';
  import { formatTime } from '$lib/utils';

  interface Props {
    taskId: string;
    hasChunks?: boolean;
    segments?: SpeechSegment[];
    chunkPaths?: string[];
  }

  let {
    taskId,
    hasChunks = false,
    segments = [],
    chunkPaths = [],
  }: Props = $props();

  const API_BASE = 'http://localhost:8000';
  let showChunkList = $state(false);

  function getChunkDownloadUrl(chunkPath: string): string {
    const filename = chunkPath.split(/[/\\]/).pop() || '';
    return `${API_BASE}/download/chunk/${taskId}/${filename}`;
  }

  function formatSegmentLabel(segment: SpeechSegment, index: number): string {
    return `Chunk ${index + 1}: ${formatTime(segment.start)} - ${formatTime(segment.end)}`;
  }
</script>

<div class="space-y-3">
  <h3
    class="text-sm font-semibold text-slate-300 uppercase tracking-wide flex items-center gap-2"
  >
    <Download size={16} />
    Download Results
  </h3>

  <!-- Main download options -->
  <div class="grid grid-cols-2 gap-2">
    <!-- CSV -->
    <a
      href={getDownloadCsvUrl(taskId)}
      target="_blank"
      rel="noopener"
      class="flex items-center gap-2 px-3 py-2 bg-slate-700 hover:bg-slate-600 rounded-lg text-sm text-slate-200 transition-colors"
    >
      <FileSpreadsheet size={16} class="text-green-400" />
      CSV
    </a>

    <!-- JSON -->
    <a
      href={getDownloadJsonUrl(taskId)}
      target="_blank"
      rel="noopener"
      class="flex items-center gap-2 px-3 py-2 bg-slate-700 hover:bg-slate-600 rounded-lg text-sm text-slate-200 transition-colors"
    >
      <FileJson size={16} class="text-yellow-400" />
      JSON
    </a>

    {#if hasChunks}
      <!-- ZIP all chunks -->
      <a
        href={getDownloadZipUrl(taskId)}
        target="_blank"
        rel="noopener"
        class="flex items-center gap-2 px-3 py-2 bg-cyan-700 hover:bg-cyan-600 rounded-lg text-sm text-slate-200 transition-colors"
      >
        <FileArchive size={16} class="text-cyan-300" />
        All Chunks (ZIP)
      </a>

      <!-- Merged WAV -->
      <a
        href={getDownloadMergedUrl(taskId)}
        target="_blank"
        rel="noopener"
        class="flex items-center gap-2 px-3 py-2 bg-purple-700 hover:bg-purple-600 rounded-lg text-sm text-slate-200 transition-colors"
      >
        <Music size={16} class="text-purple-300" />
        Merged WAV
      </a>
    {/if}
  </div>

  <!-- Individual chunk downloads -->
  {#if hasChunks && segments.length > 0}
    <div class="pt-2 border-t border-slate-700">
      <button
        onclick={() => (showChunkList = !showChunkList)}
        class="flex items-center justify-between w-full text-sm text-slate-400 hover:text-slate-300 transition-colors"
      >
        <span>Individual Chunks ({segments.length})</span>
        {#if showChunkList}
          <ChevronUp size={16} />
        {:else}
          <ChevronDown size={16} />
        {/if}
      </button>

      {#if showChunkList}
        <div class="mt-2 max-h-48 overflow-y-auto space-y-1 pr-1">
          {#each segments as segment, i}
            <a
              href={chunkPaths[i] ? getChunkDownloadUrl(chunkPaths[i]) : '#'}
              target="_blank"
              rel="noopener"
              class="flex items-center justify-between px-2 py-1.5 bg-slate-800 hover:bg-slate-700 rounded text-xs text-slate-300 transition-colors"
            >
              <span class="font-mono">
                {formatSegmentLabel(segment, i)}
              </span>
              <Download size={12} class="text-slate-500" />
            </a>
          {/each}
        </div>
      {/if}
    </div>
  {/if}

  {#if !hasChunks}
    <p class="text-xs text-slate-500 italic">
      Enable "Save audio chunks" to download individual speech segments
    </p>
  {/if}
</div>
