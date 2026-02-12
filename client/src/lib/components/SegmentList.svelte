<script lang="ts">
  import type { SpeechSegment } from '$lib/types';
  import { formatTime, formatPercent } from '$lib/utils';

  interface Props {
    segments: SpeechSegment[];
    onSegmentClick?: (segment: SpeechSegment) => void;
  }

  let { segments, onSegmentClick }: Props = $props();
</script>

<div class="space-y-2">
  <h3 class="text-sm font-semibold text-slate-300 uppercase tracking-wide">
    Detected Segments ({segments.length})
  </h3>

  {#if segments.length === 0}
    <p class="text-slate-500 text-sm py-4 text-center">
      No speech segments detected
    </p>
  {:else}
    <div class="segment-list max-h-64 overflow-y-auto space-y-1 pr-1">
      {#each segments as segment, i}
        <button
          class="w-full flex items-center justify-between px-3 py-2 bg-slate-800/50 hover:bg-slate-700/50 rounded-lg transition-colors text-left group"
          onclick={() => onSegmentClick?.(segment)}
        >
          <div class="flex items-center gap-3">
            <span class="text-xs text-slate-500 font-mono w-6">#{i + 1}</span>
            <div class="w-2 h-2 rounded-full bg-rose-500"></div>
            <span class="text-sm font-mono text-slate-300">
              {formatTime(segment.start)} → {formatTime(segment.end)}
            </span>
          </div>
          <div class="flex items-center gap-3">
            {#if segment.probability !== undefined}
              <span
                class="text-xs text-emerald-400 font-mono bg-emerald-900/30 px-1.5 py-0.5 rounded"
              >
                {formatPercent(segment.probability)}
              </span>
            {/if}
            <span
              class="text-xs text-slate-500 group-hover:text-slate-400 font-mono"
            >
              {(segment.end - segment.start).toFixed(2)}s
            </span>
          </div>
        </button>
      {/each}
    </div>
  {/if}
</div>

<style>
  /* Custom scrollbar styling for segment list */
  .segment-list {
    scrollbar-width: thin;
    scrollbar-color: #475569 #1e293b;
  }

  .segment-list::-webkit-scrollbar {
    width: 6px;
  }

  .segment-list::-webkit-scrollbar-track {
    background: #1e293b;
    border-radius: 3px;
  }

  .segment-list::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 3px;
  }

  .segment-list::-webkit-scrollbar-thumb:hover {
    background: #64748b;
  }
</style>
