<script lang="ts">
  import { Upload, FilePlay } from 'lucide-svelte';
  import { cn } from '$lib/utils';

  interface Props {
    onFileSelect: (file: File) => void;
    disabled?: boolean;
  }

  let { onFileSelect, disabled = false }: Props = $props();

  let isDragOver = $state(false);
  let inputRef: HTMLInputElement;

  function isValidMediaFile(file: File): boolean {
    return file.type.startsWith('audio/') || file.type.startsWith('video/');
  }

  function handleDragOver(e: DragEvent) {
    e.preventDefault();
    if (!disabled) isDragOver = true;
  }

  function handleDragLeave(e: DragEvent) {
    e.preventDefault();
    isDragOver = false;
  }

  function handleDrop(e: DragEvent) {
    e.preventDefault();
    isDragOver = false;
    
    if (disabled) return;
    
    const file = e.dataTransfer?.files[0];
    if (file && isValidMediaFile(file)) {
      onFileSelect(file);
    }
  }

  function handleClick() {
    if (!disabled) inputRef?.click();
  }

  function handleFileChange(e: Event) {
    const target = e.target as HTMLInputElement;
    const file = target.files?.[0];
    if (file) {
      onFileSelect(file);
      target.value = '';
    }
  }
</script>

<div
  role="button"
  tabindex={disabled ? -1 : 0}
  class={cn(
    'relative flex flex-col items-center justify-center gap-4 p-8',
    'border-2 border-dashed rounded-xl transition-all duration-200',
    'cursor-pointer select-none',
    isDragOver && 'border-cyan-400 bg-cyan-500/10 scale-[1.02]',
    !isDragOver && !disabled && 'border-slate-600 hover:border-slate-500 hover:bg-slate-800/50',
    disabled && 'opacity-50 cursor-not-allowed border-slate-700'
  )}
  ondragover={handleDragOver}
  ondragleave={handleDragLeave}
  ondrop={handleDrop}
  onclick={handleClick}
  onkeydown={(e) => e.key === 'Enter' && handleClick()}
>
  <input
    bind:this={inputRef}
    type="file"
    accept="audio/*,video/*"
    class="hidden"
    onchange={handleFileChange}
    {disabled}
  />
  
  <div class={cn(
    'p-4 rounded-full transition-colors',
    isDragOver ? 'bg-cyan-500/20 text-cyan-400' : 'bg-slate-700 text-slate-400'
  )}>
    {#if isDragOver}
      <FilePlay size={32} />
    {:else}
      <Upload size={32} />
    {/if}
  </div>
  
  <div class="text-center">
    <p class="text-lg font-medium text-slate-200">
      {#if isDragOver}
        Drop media file here
      {:else}
        Drag & drop audio or video file
      {/if}
    </p>
    <p class="text-sm text-slate-500 mt-1">
      or click to browse
    </p>
  </div>
  
  <p class="text-xs text-slate-600">
    Supports WAV, MP3, FLAC, OGG, MP4, WebM, MKV
  </p>
</div>

