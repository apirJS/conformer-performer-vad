<script lang="ts">
  import { AudioWaveform } from 'lucide-svelte';

  interface Props {
    message?: string;
  }

  let { message = 'Upload an audio file to get started' }: Props = $props();
</script>

<div
  class="flex items-center justify-center min-h-[400px] border-2 border-dashed border-slate-700 rounded-xl"
>
  <div class="text-center">
    <AudioWaveform size={48} class="mx-auto mb-4 text-slate-600" />
    <p class="text-slate-500">
      {message}
    </p>
  </div>
</div>
