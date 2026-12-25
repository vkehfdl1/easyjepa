'use client';

import * as React from 'react';
import {
  CornerDownLeft,
  Cpu,
  Loader2,
  Play,
  RotateCcw,
  Square,
  Wrench,
} from 'lucide-react';
import type { ArenaMode, ControlMode, TaskKind } from '@/lib/contracts';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';

export interface TaskPresetOption {
  taskKind: TaskKind;
  label: string;
  goalText: string;
}

export interface CommandDockProps {
  presets: TaskPresetOption[];
  activeTaskKind: TaskKind;
  goalPrompt: string;
  onGoalPromptChange: (value: string) => void;
  onSelectTask: (taskKind: TaskKind) => void;
  onSubmitGoalPrompt: () => void;
  controlMode: ControlMode;
  onControlModeChange: (mode: ControlMode) => void;
  arenaMode: ArenaMode;
  isPolicyReady: boolean;
  isRunning: boolean;
  isTraining: boolean;
  isBusy: boolean;
  busyLabel: string;
  progress: number | null;
  onRunToggle: () => void;
  onTrainAction: () => void;
  onStopTraining: () => void;
  onFixAndLearn: () => void;
  onResetScene: () => void;
}

export function CommandDock({
  presets,
  activeTaskKind,
  goalPrompt,
  onGoalPromptChange,
  onSelectTask,
  onSubmitGoalPrompt,
  controlMode,
  onControlModeChange,
  arenaMode,
  isPolicyReady,
  isRunning,
  isTraining,
  isBusy,
  busyLabel,
  progress,
  onRunToggle,
  onTrainAction,
  onStopTraining,
  onFixAndLearn,
  onResetScene,
}: CommandDockProps) {
  const handleFormSubmit = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onSubmitGoalPrompt();
  };

  const runButtonLabel = isBusy && !isTraining
    ? busyLabel
    : isRunning
      ? 'Stop'
      : 'Run Policy';

  const trainButtonLabel = isTraining
    ? busyLabel || 'Training'
    : arenaMode === 'compare'
      ? 'Train Compare'
      : 'Train (MPS)';

  return (
    <div className="pointer-events-none fixed inset-x-0 bottom-5 z-30 flex flex-col items-center gap-2 px-4">
      <div className="pointer-events-auto relative w-full max-w-2xl overflow-hidden rounded-2xl border border-white/10 bg-[#111113]/88 shadow-[0_16px_48px_rgba(0,0,0,0.55)] backdrop-blur-xl">
        {progress !== null && (
          <div className="h-[2px] w-full bg-white/[0.06]">
            <div
              className="h-full bg-zinc-100 transition-[width] duration-150"
              style={{ width: `${Math.min(100, Math.max(2, progress * 100))}%` }}
            />
          </div>
        )}

        <div className="flex flex-col gap-2.5 p-3">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1">
              {presets.map((preset) => {
                const active = preset.taskKind === activeTaskKind;
                return (
                  <button
                    key={preset.taskKind}
                    type="button"
                    disabled={isBusy}
                    onClick={() => onSelectTask(preset.taskKind)}
                    className={cn(
                      'h-7 rounded-lg px-2.5 text-xs font-medium transition-colors duration-150 cursor-pointer disabled:pointer-events-none disabled:opacity-45',
                      active
                        ? 'border border-white/12 bg-zinc-800/95 text-zinc-50'
                        : 'border border-transparent text-zinc-400 hover:bg-white/[0.05] hover:text-zinc-200',
                    )}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>

            <div className="hidden h-4 w-px bg-white/10 sm:block" />

            <form
              onSubmit={handleFormSubmit}
              className="flex min-w-[200px] flex-1 items-center gap-1.5 rounded-lg border border-white/[0.08] bg-zinc-950/75 px-2.5 py-1 focus-within:border-white/20"
            >
              <input
                type="text"
                value={goalPrompt}
                onChange={(event) => onGoalPromptChange(event.target.value)}
                disabled={isBusy}
                placeholder="Pick red cube to green zone"
                aria-label="Goal instruction"
                className="w-full bg-transparent text-xs text-zinc-100 placeholder:text-zinc-500 focus:outline-none disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={isBusy}
                aria-label="Apply goal instruction"
                title="Apply goal instruction"
                className="inline-flex h-5 w-5 shrink-0 items-center justify-center rounded text-zinc-400 transition-colors hover:bg-white/[0.08] hover:text-zinc-100 disabled:pointer-events-none disabled:opacity-40 cursor-pointer"
              >
                <CornerDownLeft className="h-3.5 w-3.5" />
              </button>
            </form>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
            <div className="flex items-center gap-2">
              <Button
                type="button"
                variant="default"
                size="sm"
                disabled={isBusy || (!isPolicyReady && !isRunning)}
                onClick={onRunToggle}
                className="h-8 min-w-[112px] rounded-lg px-3.5 font-medium tabular-nums"
              >
                {isBusy && !isTraining ? (
                  <Loader2 className="h-3.5 w-3.5 animate-spin" />
                ) : isRunning ? (
                  <Square className="h-3 w-3 fill-current" />
                ) : (
                  <Play className="h-3.5 w-3.5 fill-current" />
                )}
                <span>{runButtonLabel}</span>
              </Button>

              {isTraining ? (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  onClick={onStopTraining}
                  className="h-8 rounded-lg px-3 text-xs text-zinc-200 tabular-nums"
                  title="Stop MPS training"
                >
                  <Loader2 className="h-3.5 w-3.5 animate-spin text-zinc-300" />
                  <span>{trainButtonLabel}</span>
                </Button>
              ) : (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  disabled={isBusy}
                  onClick={onTrainAction}
                  className="h-8 rounded-lg px-3 text-xs text-zinc-200"
                  title="Collect MuJoCo demos and train on PyTorch MPS"
                >
                  <Cpu className="h-3.5 w-3.5 text-zinc-400" />
                  <span>{trainButtonLabel}</span>
                </Button>
              )}

              <div
                role="group"
                aria-label="Control planner mode"
                className="inline-flex h-8 items-center rounded-lg border border-white/10 bg-zinc-950/80 p-0.5"
              >
                <button
                  type="button"
                  onClick={() => onControlModeChange('intact')}
                  className={cn(
                    'h-full rounded-md px-2.5 text-xs font-medium transition-colors duration-150 cursor-pointer',
                    controlMode === 'intact'
                      ? 'bg-zinc-800 text-zinc-50'
                      : 'text-zinc-400 hover:text-zinc-200',
                  )}
                  title="Search-free direct intent-to-action inference"
                >
                  INTACT
                </button>
                <button
                  type="button"
                  onClick={() => onControlModeChange('cem')}
                  className={cn(
                    'h-full rounded-md px-2.5 text-xs font-medium transition-colors duration-150 cursor-pointer',
                    controlMode === 'cem'
                      ? 'bg-zinc-800 text-zinc-50'
                      : 'text-zinc-400 hover:text-zinc-200',
                  )}
                  title="Cross-entropy method search in JEPA latent space"
                >
                  CEM
                </button>
              </div>
            </div>

            <div className="flex items-center gap-1.5">
              {arenaMode === 'single' && (
                <Button
                  type="button"
                  variant="secondary"
                  size="sm"
                  disabled={isBusy || !isPolicyReady}
                  onClick={onFixAndLearn}
                  className="h-8 rounded-lg px-3 text-xs text-zinc-200"
                  title="Record MuJoCo recovery from current state and fine-tune on MPS"
                >
                  <Wrench className="h-3.5 w-3.5 text-zinc-400" />
                  <span>Fix &amp; Learn</span>
                </Button>
              )}

              <Button
                type="button"
                variant="ghost"
                size="icon"
                disabled={isBusy}
                onClick={onResetScene}
                aria-label="Reset scene"
                title="Reset scene"
                className="h-8 w-8 rounded-lg border border-white/[0.08] bg-zinc-900/60 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
              >
                <RotateCcw className="h-3.5 w-3.5" />
              </Button>
            </div>
          </div>
        </div>
      </div>

      <p className="pointer-events-none max-w-2xl text-center text-[11px] text-zinc-500 select-none">
        Drag any cube in 3D mid-flight · Click table to move goal · Translucent arm = World Model Imagination · Floor glow = JEPA Energy
      </p>
    </div>
  );
}
