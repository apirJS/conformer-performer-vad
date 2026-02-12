<script lang="ts">
  import { cn } from '$lib/utils';

  interface Tab {
    id: string;
    label: string;
  }

  interface Props {
    tabs: Tab[];
    activeTab: string;
    onTabChange: (tabId: string) => void;
  }

  let { tabs, activeTab, onTabChange }: Props = $props();
</script>

<div class="flex gap-2 border-b border-slate-700">
  {#each tabs as tab}
    <button
      onclick={() => onTabChange(tab.id)}
      class={cn(
        'px-4 py-2 text-sm font-medium transition-colors',
        activeTab === tab.id
          ? 'text-cyan-400 border-b-2 border-cyan-400'
          : 'text-slate-400 hover:text-slate-300'
      )}
    >
      {tab.label}
    </button>
  {/each}
</div>
