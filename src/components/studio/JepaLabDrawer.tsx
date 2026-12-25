'use client';

import * as React from 'react';
import { RefreshCw } from 'lucide-react';
import {
  LATENT_DIM,
  OBS_SIZE,
  type EpochMetrics,
  type ModelSummary,
  type RegularizerMode,
} from '@/lib/contracts';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import { Separator } from '@/components/ui/separator';
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from '@/components/ui/sheet';
import { Switch } from '@/components/ui/switch';
import { RankChart } from '@/components/studio/RankChart';

export interface JepaLabDrawerProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  backendLabel: string;
  mujocoVersion: string;
  torchVersion: string;
  regularizer: RegularizerMode;
  onRegularizerChange: (mode: RegularizerMode) => void;
  onFreshRetrain: () => void;
  isBusy: boolean;
  primarySummary: ModelSummary | null;
  leftSummary?: ModelSummary | null;
  history: EpochMetrics[];
  compareHistory?: EpochMetrics[];
  overheadRgbB64: string | null;
  wristRgbB64: string | null;
  imaginedRgbB64: string | null;
  showGhostArm: boolean;
  onShowGhostArmChange: (checked: boolean) => void;
  showEnergyFloor: boolean;
  onShowEnergyFloorChange: (checked: boolean) => void;
}

const REGULARIZER_META: Record<
  RegularizerMode,
  { label: string; description: string }
> = {
  sadl: {
    label: 'SADL',
    description: 'Balances pre-projector encoder supply H against projector demand Z',
  },
  sigreg: {
    label: 'SIGReg',
    description: 'Applies isotropic variance and covariance on post-projector Z only',
  },
  vanilla: {
    label: 'Vanilla',
    description: 'Unregularized JEPA baseline showing natural representation collapse',
  },
};

function formatParamCount(count: number): string {
  if (!Number.isFinite(count) || count <= 0) {
    return '—';
  }
  if (count >= 1_000_000) {
    return `${(count / 1_000_000).toFixed(2)}M`;
  }
  if (count >= 1_000) {
    return `${(count / 1_000).toFixed(0)}K`;
  }
  return String(count);
}

function formatDeviceLabel(device: string): string {
  const lower = device.toLowerCase();
  if (lower.includes('mps')) {
    return 'Apple MPS';
  }
  if (lower.includes('cuda')) {
    return 'CUDA';
  }
  if (lower.includes('cpu')) {
    return 'CPU';
  }
  return device || 'PyTorch';
}

function VisionFrameCard({
  label,
  src,
}: {
  label: string;
  src: string | null;
}) {
  return (
    <div className="flex flex-col gap-1.5">
      <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-white/10 bg-zinc-950">
        {src ? (
          <img
            src={src}
            alt={label}
            width={OBS_SIZE}
            height={OBS_SIZE}
            className="h-full w-full object-cover"
            style={{ imageRendering: 'pixelated' }}
          />
        ) : (
          <div className="flex h-full w-full items-center justify-center text-[10px] text-zinc-600">
            Idle
          </div>
        )}
      </div>
      <span className="text-[11px] text-zinc-400">{label}</span>
    </div>
  );
}

export function JepaLabDrawer({
  open,
  onOpenChange,
  backendLabel,
  mujocoVersion,
  torchVersion,
  regularizer,
  onRegularizerChange,
  onFreshRetrain,
  isBusy,
  primarySummary,
  leftSummary,
  history,
  compareHistory,
  overheadRgbB64,
  wristRgbB64,
  imaginedRgbB64,
  showGhostArm,
  onShowGhostArmChange,
  showEnergyFloor,
  onShowEnergyFloorChange,
}: JepaLabDrawerProps) {
  const evalRate =
    primarySummary?.evalSuccessRate !== undefined
      ? `${Math.round(primarySummary.evalSuccessRate * 100)}%`
      : '—';

  return (
    <Sheet open={open} onOpenChange={onOpenChange}>
      <SheetContent side="right" className="flex w-full max-w-[420px] flex-col p-0">
        <SheetHeader className="border-b border-white/[0.08] px-5 py-4">
          <div className="flex items-center justify-between pr-6">
            <SheetTitle>JEPA Lab</SheetTitle>
            <span className="font-mono text-[11px] text-zinc-500">
              {backendLabel}
            </span>
          </div>
          <SheetDescription>
            {LATENT_DIM}-dim latent rank, real MuJoCo vision streams, and PyTorch checkpoint telemetry
          </SheetDescription>
        </SheetHeader>

        <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
          <section className="space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-zinc-200">Regularizer</span>
              <Button
                type="button"
                variant="secondary"
                size="xs"
                disabled={isBusy}
                onClick={onFreshRetrain}
              >
                <RefreshCw className="h-3 w-3 text-zinc-400" />
                <span>Fresh Retrain</span>
              </Button>
            </div>

            <div className="grid grid-cols-3 gap-1 rounded-lg border border-white/[0.08] bg-zinc-950/80 p-0.5">
              {(['sadl', 'sigreg', 'vanilla'] as RegularizerMode[]).map((mode) => (
                <button
                  key={mode}
                  type="button"
                  disabled={isBusy}
                  onClick={() => onRegularizerChange(mode)}
                  className={cn(
                    'h-7 rounded-md text-xs font-medium transition-colors duration-150 cursor-pointer disabled:pointer-events-none disabled:opacity-45',
                    regularizer === mode
                      ? 'bg-zinc-800 text-zinc-50'
                      : 'text-zinc-400 hover:text-zinc-200',
                  )}
                >
                  {REGULARIZER_META[mode].label}
                </button>
              ))}
            </div>

            <p className="text-xs leading-relaxed text-zinc-400">
              {REGULARIZER_META[regularizer].description}
            </p>
          </section>

          <Separator />

          <section>
            <RankChart
              history={history}
              compareHistory={compareHistory}
              primaryLabel={REGULARIZER_META[regularizer].label}
            />
          </section>

          <Separator />

          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-zinc-200">MuJoCo vision strip</span>
              <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
                {OBS_SIZE}×{OBS_SIZE} RGB
              </span>
            </div>
            <div className="grid grid-cols-3 gap-2.5">
              <VisionFrameCard label="Overhead cam" src={overheadRgbB64} />
              <VisionFrameCard label="Wrist cam" src={wristRgbB64} />
              <VisionFrameCard label="Imagined t+1" src={imaginedRgbB64} />
            </div>
          </section>

          <Separator />

          <section className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-zinc-200">PyTorch checkpoint</span>
              <span className="font-mono text-[11px] text-zinc-500 tabular-nums">
                MuJoCo {mujocoVersion || '3.x'} · Torch {torchVersion || '2.x'}
              </span>
            </div>

            <div className="grid grid-cols-2 gap-2">
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3 py-2.5">
                <div className="text-[11px] text-zinc-500">Device</div>
                <div className="mt-0.5 font-mono text-xs font-medium text-zinc-100">
                  {primarySummary ? formatDeviceLabel(primarySummary.device) : '—'}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3 py-2.5">
                <div className="text-[11px] text-zinc-500">Parameters</div>
                <div className="mt-0.5 font-mono text-xs font-medium text-zinc-100 tabular-nums">
                  {primarySummary ? formatParamCount(primarySummary.parameterCount) : '—'}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3 py-2.5">
                <div className="text-[11px] text-zinc-500">Verified eval</div>
                <div className="mt-0.5 font-mono text-xs font-medium text-emerald-300 tabular-nums">
                  {evalRate}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3 py-2.5">
                <div className="text-[11px] text-zinc-500">Epochs trained</div>
                <div className="mt-0.5 font-mono text-xs font-medium text-zinc-100 tabular-nums">
                  {primarySummary ? primarySummary.trainedEpochs : '—'}
                </div>
              </div>
            </div>

            {leftSummary && leftSummary.latestMetrics && (
              <div className="flex items-center justify-between rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3.5 py-2 text-xs">
                <span className="text-zinc-400">Vanilla baseline eval</span>
                <span className="font-mono text-[11px] text-amber-300 tabular-nums">
                  H {leftSummary.latestMetrics.encoderRank.toFixed(1)}/{LATENT_DIM}
                  {leftSummary.evalSuccessRate !== undefined
                    ? ` · ${Math.round(leftSummary.evalSuccessRate * 100)}%`
                    : ''}
                </span>
              </div>
            )}
          </section>

          <Separator />

          <section className="space-y-2.5 pb-2">
            <span className="text-xs font-medium text-zinc-200">Viewport overlays</span>
            <div className="divide-y divide-white/[0.06] rounded-xl border border-white/[0.08] bg-zinc-950/60">
              <label className="flex h-10 cursor-pointer items-center justify-between px-3.5 text-xs text-zinc-200">
                <span>Ghost imagination arm</span>
                <Switch
                  checked={showGhostArm}
                  onCheckedChange={onShowGhostArmChange}
                />
              </label>
              <label className="flex h-10 cursor-pointer items-center justify-between px-3.5 text-xs text-zinc-200">
                <span>Latent energy floor</span>
                <Switch
                  checked={showEnergyFloor}
                  onCheckedChange={onShowEnergyFloorChange}
                />
              </label>
            </div>
          </section>
        </div>
      </SheetContent>
    </Sheet>
  );
}
