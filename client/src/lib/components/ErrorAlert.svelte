<script lang="ts">
  import { AlertCircle } from 'lucide-svelte';

  interface Props {
    message: string;
  }

  let { message }: Props = $props();
</script>

<div
  class="flex items-center gap-3 p-4 bg-red-900/20 border border-red-800 rounded-xl text-red-400"
>
  <AlertCircle size={20} />
  <span>{message}</span>
</div>
