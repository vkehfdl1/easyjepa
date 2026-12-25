'use client';

import * as React from 'react';
import { cn } from '@/lib/utils';

export interface SliderProps extends Omit<React.HTMLAttributes<HTMLDivElement>, 'defaultValue'> {
  value?: number[];
  defaultValue?: number[];
  onValueChange?: (value: number[]) => void;
  min?: number;
  max?: number;
  step?: number;
  disabled?: boolean;
  name?: string;
}

const Slider = React.forwardRef<HTMLDivElement, SliderProps>(
  (
    {
      className,
      value: controlledValue,
      defaultValue = [0],
      onValueChange,
      min = 0,
      max = 100,
      step = 1,
      disabled = false,
      name,
      id,
      'aria-label': ariaLabel,
      ...props
    },
    ref,
  ) => {
    const [uncontrolledValue, setUncontrolledValue] = React.useState<number[]>(defaultValue);
    const isControlled = controlledValue !== undefined;
    const currentValues = isControlled ? controlledValue : uncontrolledValue;
    const numericValue = currentValues[0] ?? min;
    const span = max - min;
    const percent = span > 0 ? Math.min(100, Math.max(0, ((numericValue - min) / span) * 100)) : 0;

    const handleChange = (event: React.ChangeEvent<HTMLInputElement>) => {
      const next = [Number(event.target.value)];
      if (!isControlled) {
        setUncontrolledValue(next);
      }
      onValueChange?.(next);
    };

    return (
      <div
        ref={ref}
        className={cn(
          'relative flex w-full touch-none select-none items-center py-1.5',
          disabled && 'opacity-45',
          className,
        )}
        {...props}
      >
        <div className="relative h-1.5 w-full grow overflow-hidden rounded-full bg-zinc-800">
          <div
            className="absolute h-full bg-zinc-100"
            style={{ width: `${percent}%` }}
          />
        </div>
        <div
          className="pointer-events-none absolute h-3.5 w-3.5 -translate-x-1/2 rounded-full border border-zinc-950 bg-zinc-100 shadow-xs transition-transform"
          style={{ left: `${percent}%` }}
        />
        <input
          id={id}
          name={name}
          type="range"
          aria-label={ariaLabel}
          min={min}
          max={max}
          step={step}
          disabled={disabled}
          value={numericValue}
          onChange={handleChange}
          className="absolute inset-0 h-full w-full cursor-pointer opacity-0 disabled:cursor-not-allowed"
        />
      </div>
    );
  },
);
Slider.displayName = 'Slider';

export { Slider };
