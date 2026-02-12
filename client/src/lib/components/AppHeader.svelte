<script lang="ts">
  import { AudioWaveform, Loader2, Server, XCircle, Box } from 'lucide-svelte';

  interface Props {
    serverOnline: boolean;
    serverDevice: string;
    serverModel: string;
    serverModelParams: number;
    isSwitchingDevice: boolean;
    isSwitchingModel: boolean;
    onDeviceSwitch: () => void;
    onModelSwitch: (model: 'small' | 'full') => void;
  }

  let {
    serverOnline,
    serverDevice,
    serverModel,
    serverModelParams,
    isSwitchingDevice,
    isSwitchingModel,
    onDeviceSwitch,
    onModelSwitch,
  }: Props = $props();

  function formatParams(params: number): string {
    if (params >= 1_000_000) {
      return `${(params / 1_000_000).toFixed(2)}M`;
    }
    return `${(params / 1_000).toFixed(0)}K`;
  }
</script>

<header class="flex items-center justify-between flex-wrap gap-4">
  <div class="flex items-center gap-3">
    <AudioWaveform size={32} class="text-cyan-400" />
    <div>
      <h1 class="text-2xl font-bold text-slate-100">
        Voice Activity Detection
      </h1>
      <p class="text-sm text-slate-500">Detect speech segments in audio</p>
    </div>
  </div>

  <!-- Server status and controls -->
  <div class="flex items-center gap-3 flex-wrap">
    <!-- Model Toggle -->
    {#if serverOnline}
      <div
        class="flex items-center gap-2 px-3 py-1.5 bg-slate-800 rounded-lg border border-slate-700"
      >
        <Box size={14} class="text-slate-400" />
        <div
          class="flex items-center bg-slate-950 p-0.5 rounded-md border border-slate-700/50"
        >
          <button
            class="px-2.5 py-0.5 text-[10px] font-bold rounded-[4px] transition-all flex items-center gap-1 {serverModel ===
            'small'
              ? 'bg-emerald-900/40 text-emerald-400 shadow-sm ring-1 ring-emerald-800/50'
              : 'text-slate-500 hover:text-slate-400'}"
            onclick={() => serverModel !== 'small' && onModelSwitch('small')}
            disabled={isSwitchingModel || serverModel === 'small'}
            title="Small model (461K params)"
          >
            {#if isSwitchingModel && serverModel !== 'small'}
              <Loader2 size={10} class="animate-spin" />
            {:else}
              Small
            {/if}
          </button>
          <button
            class="px-2.5 py-0.5 text-[10px] font-bold rounded-[4px] transition-all flex items-center gap-1 {serverModel ===
            'full'
              ? 'bg-purple-900/40 text-purple-400 shadow-sm ring-1 ring-purple-800/50'
              : 'text-slate-500 hover:text-slate-400'}"
            onclick={() => serverModel !== 'full' && onModelSwitch('full')}
            disabled={isSwitchingModel || serverModel === 'full'}
            title="Full model (1.28M params)"
          >
            {#if isSwitchingModel && serverModel !== 'full'}
              <Loader2 size={10} class="animate-spin" />
            {:else}
              Full
            {/if}
          </button>
        </div>
        {#if serverModelParams > 0}
          <span class="text-[10px] text-slate-500 font-mono">
            {formatParams(serverModelParams)}
          </span>
        {/if}
      </div>
    {/if}

    <!-- Server Status & Device Toggle -->
    <div
      class="flex items-center gap-3 px-3 py-1.5 bg-slate-800 rounded-lg border border-slate-700"
    >
      <Server size={14} class="text-slate-400" />

      {#if serverOnline}
        <div class="flex items-center gap-2">
          <div
            class="w-1.5 h-1.5 rounded-full bg-green-400 shadow-[0_0_8px_rgba(74,222,128,0.5)]"
          ></div>
          <span class="text-xs text-slate-300 font-medium mr-1">Online</span>

          <!-- Device Toggle -->
          <div
            class="flex items-center bg-slate-950 p-0.5 rounded-md border border-slate-700/50"
          >
            <button
              class="px-2.5 py-0.5 text-[10px] font-bold rounded-[4px] transition-all flex items-center gap-1 {serverDevice ===
              'cpu'
                ? 'bg-slate-700 text-cyan-400 shadow-sm ring-1 ring-slate-600'
                : 'text-slate-500 hover:text-slate-400'}"
              onclick={() => serverDevice !== 'cpu' && onDeviceSwitch()}
              disabled={isSwitchingDevice || serverDevice === 'cpu'}
              title="Use CPU Inference"
            >
              CPU
            </button>
            <button
              class="px-2.5 py-0.5 text-[10px] font-bold rounded-[4px] transition-all flex items-center gap-1 {serverDevice ===
              'cuda'
                ? 'bg-cyan-900/40 text-cyan-400 shadow-sm ring-1 ring-cyan-800/50'
                : 'text-slate-500 hover:text-slate-400'}"
              onclick={() => serverDevice !== 'cuda' && onDeviceSwitch()}
              disabled={isSwitchingDevice || serverDevice === 'cuda'}
              title="Use GPU (CUDA) Inference"
            >
              {#if isSwitchingDevice && serverDevice !== 'cuda'}
                <Loader2 size={10} class="animate-spin" />
              {:else}
                GPU
              {/if}
            </button>
          </div>
        </div>
      {:else}
        <XCircle size={14} class="text-red-400" />
        <span class="text-xs text-slate-400">Server Offline</span>
      {/if}
    </div>
  </div>
</header>
