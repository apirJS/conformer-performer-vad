<script lang="ts">
  import type { DetectionConfig } from '$lib/types';
  import SliderInput from './SliderInput.svelte';
  import { untrack } from 'svelte';

  interface Props {
    config: DetectionConfig;
    onConfigChange: (config: DetectionConfig) => void;
    disabled?: boolean;
  }

  let { config, onConfigChange, disabled = false }: Props = $props();
  let localConfig = $state(untrack(() => ({ ...config })));

  $effect(() => {
    localConfig = { ...config };
  });

  function updateConfig(key: keyof DetectionConfig, value: number) {
    localConfig = { ...localConfig, [key]: value };
    onConfigChange(localConfig);
  }

  function handleInput(key: keyof DetectionConfig, value: number) {
    localConfig = { ...localConfig, [key]: value };
  }
</script>

<div class="space-y-4">
  <h3 class="text-sm font-semibold text-slate-300 uppercase tracking-wide">
    Detection Settings
  </h3>

  <!-- Threshold -->
  <SliderInput
    id="threshold"
    label="Threshold"
    value={localConfig.threshold}
    min={0}
    max={1}
    step={0.01}
    isFloat={true}
    {disabled}
    onInput={(v) => handleInput('threshold', v)}
    onChange={(v) => updateConfig('threshold', v)}
  />

  <!-- Min Speech Duration -->
  <SliderInput
    id="min_speech"
    label="Min Speech (ms)"
    value={localConfig.min_speech_duration_ms}
    min={0}
    max={2000}
    rangeMax={1000}
    step={10}
    {disabled}
    onInput={(v) => handleInput('min_speech_duration_ms', v)}
    onChange={(v) => updateConfig('min_speech_duration_ms', v)}
  />

  <!-- Min Silence Duration -->
  <SliderInput
    id="min_silence"
    label="Min Silence (ms)"
    value={localConfig.min_silence_duration_ms}
    min={0}
    max={1000}
    rangeMax={500}
    step={10}
    {disabled}
    onInput={(v) => handleInput('min_silence_duration_ms', v)}
    onChange={(v) => updateConfig('min_silence_duration_ms', v)}
  />

  <!-- Speech Padding -->
  <SliderInput
    id="padding"
    label="Speech Pad (ms)"
    value={localConfig.speech_pad_ms}
    min={0}
    max={500}
    rangeMax={200}
    step={5}
    {disabled}
    onInput={(v) => handleInput('speech_pad_ms', v)}
    onChange={(v) => updateConfig('speech_pad_ms', v)}
  />
</div>
