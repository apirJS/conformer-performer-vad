<script lang="ts">
  import { cn } from '$lib/utils';

  interface Props {
    id: string;
    label: string;
    value: number;
    min: number;
    max: number;
    step: number;
    rangeMax?: number;
    isFloat?: boolean;
    disabled?: boolean;
    onInput?: (value: number) => void;
    onChange?: (value: number) => void;
  }

  let {
    id,
    label,
    value,
    min,
    max,
    step,
    rangeMax,
    isFloat = false,
    disabled = false,
    onInput,
    onChange,
  }: Props = $props();

  // Use rangeMax if provided, otherwise use max
  let sliderMax = $derived(rangeMax ?? max);

  function handleNumberChange(e: Event) {
    const target = e.target as HTMLInputElement;
    let num = isFloat ? parseFloat(target.value) : parseInt(target.value);
    if (isNaN(num)) return;
    num = Math.max(min, Math.min(max, num));
    onChange?.(num);
  }

  function handleSliderInput(e: Event) {
    const target = e.target as HTMLInputElement;
    const num = isFloat ? parseFloat(target.value) : parseInt(target.value);
    onInput?.(num);
  }

  function handleSliderChange(e: Event) {
    const target = e.target as HTMLInputElement;
    const num = isFloat ? parseFloat(target.value) : parseInt(target.value);
    onChange?.(num);
  }
</script>

<div class="space-y-2">
  <div class="flex justify-between items-center text-sm">
    <label for={id} class="text-slate-400">{label}</label>
    <input
      type="number"
      {min}
      {max}
      {step}
      value={isFloat ? value.toFixed(2) : value}
      onchange={handleNumberChange}
      {disabled}
      class={cn(
        'w-16 px-2 py-0.5 text-right text-cyan-400 font-mono text-sm',
        'bg-slate-800 border border-slate-600 rounded',
        'focus:border-cyan-500 focus:outline-none disabled:opacity-50'
      )}
    />
  </div>
  <input
    {id}
    type="range"
    {min}
    max={sliderMax}
    {step}
    {value}
    oninput={handleSliderInput}
    onchange={handleSliderChange}
    {disabled}
    class={cn(
      'w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer',
      'accent-cyan-500 disabled:opacity-50'
    )}
  />
</div>
