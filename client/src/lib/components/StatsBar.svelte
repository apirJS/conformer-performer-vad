<script lang="ts">
  import { formatDuration, formatPercent } from '$lib/utils';
  import { Loader2, Clock, Cpu } from 'lucide-svelte';

  interface Props {
    fileName?: string;
    duration: number;
    speechRatio: number;
    segmentCount: number;
    isProcessing: boolean;
    inferenceTimeMs?: number;
    gpuMemoryMb?: number;
  }

  let {
    fileName,
    duration,
    speechRatio,
    segmentCount,
    isProcessing,
    inferenceTimeMs,
    gpuMemoryMb,
  }: Props = $props();

  function formatInferenceTime(ms: number): string {
    if (ms < 1000) {
      return `${ms.toFixed(0)}ms`;
    }
    return `${(ms / 1000).toFixed(2)}s`;
  }
</script>

<div class="flex items-center gap-4 flex-wrap">
  {#if fileName}
    <div class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm">
      <span class="text-slate-500">File:</span>
      <span class="text-slate-300 ml-1">{fileName}</span>
    </div>
  {/if}

  {#if duration > 0}
    <div class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm">
      <span class="text-slate-500">Duration:</span>
      <span class="text-cyan-400 ml-1">{formatDuration(duration)}</span>
    </div>
  {/if}

  {#if segmentCount > 0}
    <div class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm">
      <span class="text-slate-500">Speech:</span>
      <span class="text-rose-400 ml-1">{formatPercent(speechRatio)}</span>
    </div>
    <div class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm">
      <span class="text-slate-500">Segments:</span>
      <span class="text-cyan-400 ml-1">{segmentCount}</span>
    </div>
  {/if}

  {#if inferenceTimeMs !== undefined && inferenceTimeMs > 0}
    <div
      class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm flex items-center gap-1.5"
    >
      <Clock size={12} class="text-slate-500" />
      <span class="text-slate-500">Inference:</span>
      <span class="text-green-400 ml-1"
        >{formatInferenceTime(inferenceTimeMs)}</span
      >
    </div>
  {/if}

  {#if gpuMemoryMb !== undefined && gpuMemoryMb > 0}
    <div
      class="px-3 py-1.5 bg-slate-800 rounded-lg text-sm flex items-center gap-1.5"
    >
      <Cpu size={12} class="text-slate-500" />
      <span class="text-slate-500">GPU:</span>
      <span class="text-purple-400 ml-1">{gpuMemoryMb.toFixed(1)} MB</span>
    </div>
  {/if}

  {#if isProcessing}
    <div
      class="flex items-center gap-2 px-3 py-1.5 bg-cyan-900/30 text-cyan-400 rounded-lg text-sm"
    >
      <Loader2 size={14} class="animate-spin" />
      Processing...
    </div>
  {/if}
</div>
