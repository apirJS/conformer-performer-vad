<script lang="ts">
  import { onMount } from 'svelte';
  import { Mic, MicOff, Radio, Activity } from 'lucide-svelte';
  import { StreamingVAD } from '$lib/api';
  import type { DetectionConfig } from '$lib/types';
  import { cn, formatPercent } from '$lib/utils';

  interface Props {
    config: DetectionConfig;
  }

  let { config }: Props = $props();

  let isConnected = $state(false);
  let isRecording = $state(false);
  let isSpeech = $state(false);
  let probability = $state(0);
  let statusMessage = $state('');
  let error = $state<string | null>(null);

  let streamingVAD: StreamingVAD | null = null;
  let mediaRecorder: MediaRecorder | null = null;
  let audioContext: AudioContext | null = null;
  let stream: MediaStream | null = null;

  onMount(() => {
    streamingVAD = new StreamingVAD();

    streamingVAD.on('result', (result) => {
      console.log('VAD result:', result); // Debug
      isSpeech = result.is_speech;
      probability = result.probability;
    });

    streamingVAD.on('status', (msg) => {
      statusMessage = msg;
    });

    streamingVAD.on('error', (msg) => {
      error = msg;
    });

    streamingVAD.on('connect', () => {
      isConnected = true;
      statusMessage = 'Connected';
    });

    streamingVAD.on('disconnect', () => {
      isConnected = false;
      isRecording = false;
      statusMessage = 'Disconnected';
    });

    return () => {
      stopRecording();
      streamingVAD?.disconnect();
    };
  });

  async function connect() {
    try {
      error = null;
      await streamingVAD?.connect();
      streamingVAD?.updateConfig(config);
    } catch (e) {
      error = 'Failed to connect to server';
    }
  }

  function disconnect() {
    stopRecording();
    streamingVAD?.disconnect();
    isConnected = false;
  }

  async function startRecording() {
    try {
      error = null;
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });

      audioContext = new AudioContext({ sampleRate: 16000 });
      const source = audioContext.createMediaStreamSource(stream);
      const processor = audioContext.createScriptProcessor(4096, 1, 1);

      processor.onaudioprocess = (e) => {
        if (!isRecording || !streamingVAD?.isConnected) return;

        const inputData = e.inputBuffer.getChannelData(0);
        // Convert float32 to int16
        const int16Data = new Int16Array(inputData.length);
        for (let i = 0; i < inputData.length; i++) {
          const s = Math.max(-1, Math.min(1, inputData[i]));
          int16Data[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
        }
        streamingVAD?.sendAudio(int16Data);
      };

      source.connect(processor);
      processor.connect(audioContext.destination);

      isRecording = true;
      statusMessage = 'Recording...';
    } catch (e) {
      error = 'Failed to access microphone';
    }
  }

  function stopRecording() {
    isRecording = false;
    isSpeech = false;
    probability = 0;

    if (stream) {
      stream.getTracks().forEach((t) => t.stop());
      stream = null;
    }

    if (audioContext) {
      audioContext.close();
      audioContext = null;
    }

    statusMessage = isConnected ? 'Ready' : 'Disconnected';
  }

  function toggleRecording() {
    if (isRecording) {
      stopRecording();
    } else {
      startRecording();
    }
  }

  // Update config when props change
  $effect(() => {
    if (isConnected && streamingVAD) {
      streamingVAD.updateConfig(config);
    }
  });
</script>

<div class="space-y-4">
  <div class="flex items-center justify-between">
    <h3
      class="text-sm font-semibold text-slate-300 uppercase tracking-wide flex items-center gap-2"
    >
      <Radio
        size={16}
        class={isConnected ? 'text-green-400' : 'text-slate-500'}
      />
      Real-time Streaming
    </h3>

    <div class="flex items-center gap-2">
      {#if !isConnected}
        <button
          onclick={connect}
          class="px-3 py-1.5 bg-cyan-600 hover:bg-cyan-500 text-white text-sm rounded-lg transition-colors"
        >
          Connect
        </button>
      {:else}
        <button
          onclick={disconnect}
          class="px-3 py-1.5 bg-slate-600 hover:bg-slate-500 text-white text-sm rounded-lg transition-colors"
        >
          Disconnect
        </button>
      {/if}
    </div>
  </div>

  {#if error}
    <div
      class="p-3 bg-red-900/20 border border-red-800 rounded-lg text-red-400 text-sm"
    >
      {error}
    </div>
  {/if}

  {#if isConnected}
    <!-- Recording controls -->
    <div class="flex items-center gap-4">
      <button
        onclick={toggleRecording}
        class={cn(
          'flex items-center gap-2 px-4 py-2 rounded-lg font-medium transition-all',
          isRecording
            ? 'bg-rose-600 hover:bg-rose-500 text-white animate-pulse'
            : 'bg-slate-700 hover:bg-slate-600 text-slate-200'
        )}
      >
        {#if isRecording}
          <MicOff size={18} />
          Stop Recording
        {:else}
          <Mic size={18} />
          Start Recording
        {/if}
      </button>

      <span class="text-sm text-slate-500">{statusMessage}</span>
    </div>

    <!-- Real-time indicator -->
    {#if isRecording}
      <div class="p-4 bg-slate-800/50 rounded-xl border border-slate-700">
        <div class="flex items-center gap-4">
          <!-- Speech indicator -->
          <div
            class={cn(
              'w-16 h-16 rounded-full flex items-center justify-center transition-all duration-100',
              isSpeech
                ? 'bg-rose-500/20 border-2 border-rose-500 shadow-lg shadow-rose-500/20'
                : 'bg-slate-700 border-2 border-slate-600'
            )}
          >
            <Activity
              size={24}
              class={cn(
                'transition-colors',
                isSpeech ? 'text-rose-400' : 'text-slate-500'
              )}
            />
          </div>

          <div class="flex-1">
            <div class="flex items-center justify-between mb-2">
              <span class="text-sm text-slate-400">Speech Probability</span>
              <span
                class={cn(
                  'font-mono text-sm',
                  isSpeech ? 'text-rose-400' : 'text-slate-400'
                )}
              >
                {formatPercent(probability)}
              </span>
            </div>

            <!-- Probability bar -->
            <div class="h-2 bg-slate-700 rounded-full overflow-hidden">
              <div
                class={cn(
                  'h-full transition-all duration-100 rounded-full',
                  isSpeech ? 'bg-rose-500' : 'bg-cyan-500'
                )}
                style="width: {probability * 100}%"
              ></div>
            </div>
          </div>
        </div>

        <!-- Speech label -->
        <div class="mt-4 text-center">
          <span
            class={cn(
              'text-lg font-semibold',
              isSpeech ? 'text-rose-400' : 'text-slate-500'
            )}
          >
            {isSpeech ? '🎤 Speech Detected' : '🔇 Silence'}
          </span>
        </div>
      </div>
    {/if}
  {:else}
    <p class="text-slate-500 text-sm">
      Connect to enable real-time voice activity detection using your
      microphone.
    </p>
  {/if}
</div>
