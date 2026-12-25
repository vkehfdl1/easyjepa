'use client';

import * as React from 'react';
import { LATENT_DIM, type EpochMetrics } from '@/lib/contracts';
import { Badge } from '@/components/ui/badge';

export interface RankChartProps {
  history: EpochMetrics[];
  compareHistory?: EpochMetrics[];
  compareLabel?: string;
  primaryLabel?: string;
}

function buildPolyline(
  values: number[],
  width: number,
  height: number,
  padX: number,
  padY: number,
  minVal: number,
  maxVal: number,
): string {
  if (values.length === 0) {
    return '';
  }
  const innerW = width - padX * 2;
  const innerH = height - padY * 2;
  const span = Math.max(maxVal - minVal, 1e-6);

  return values
    .map((val, idx) => {
      const x =
        values.length === 1
          ? padX + innerW / 2
          : padX + (idx / (values.length - 1)) * innerW;
      const clamped = Math.min(Math.max(val, minVal), maxVal);
      const y = padY + innerH - ((clamped - minVal) / span) * innerH;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');
}

export function RankChart({
  history,
  compareHistory,
  compareLabel = 'Vanilla H',
  primaryLabel = 'Encoder H',
}: RankChartProps) {
  const latest = history.length > 0 ? history[history.length - 1] : null;
  const compareLatest =
    compareHistory && compareHistory.length > 0
      ? compareHistory[compareHistory.length - 1]
      : null;

  const rankW = 340;
  const rankH = 128;
  const lossW = 340;
  const lossH = 84;
  const padX = 28;
  const padY = 12;

  const encoderSeries = history.map((m) => m.encoderRank);
  const projectorSeries = history.map((m) => m.projectorRank);
  const compareSeries = compareHistory ? compareHistory.map((m) => m.encoderRank) : [];

  const fwdSeries = history.map((m) => m.fwdLoss);
  const goalSeries = history.map((m) => m.goalActionLoss);
  const allLosses = [...fwdSeries, ...goalSeries].filter((v) => Number.isFinite(v));
  const maxLoss = allLosses.length > 0 ? Math.max(...allLosses, 0.05) : 1;

  const rankTicks = [LATENT_DIM, Math.round(LATENT_DIM / 2), 0];
  const collapseThreshold = 12;
  const collapseY =
    padY + (rankH - padY * 2) - (collapseThreshold / LATENT_DIM) * (rankH - padY * 2);

  if (history.length === 0) {
    return (
      <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 px-4 py-7 text-center">
        <p className="text-xs text-zinc-400">
          Load a checkpoint or train on MPS to inspect rank dynamics
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3.5">
        <div className="mb-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span className="text-xs font-medium text-zinc-200">Effective rank</span>
            {latest?.collapseWarning && (
              <Badge variant="destructive" className="h-4 px-1.5 text-[10px]">
                Collapse
              </Badge>
            )}
          </div>
          {latest && (
            <div className="flex items-center gap-2.5 font-mono text-[11px] tabular-nums">
              <span className="text-zinc-100">
                H {latest.encoderRank.toFixed(1)}
              </span>
              <span className="text-zinc-400">
                Z {latest.projectorRank.toFixed(1)}
              </span>
              <span className="text-zinc-600">/ {LATENT_DIM}</span>
            </div>
          )}
        </div>

        <svg
          viewBox={`0 0 ${rankW} ${rankH}`}
          className="h-[128px] w-full overflow-visible"
          role="img"
          aria-label="Encoder rank versus projector rank over epochs"
        >
          {rankTicks.map((tick) => {
            const y =
              padY +
              (rankH - padY * 2) -
              (tick / LATENT_DIM) * (rankH - padY * 2);
            return (
              <g key={tick}>
                <line
                  x1={padX}
                  y1={y}
                  x2={rankW - 6}
                  y2={y}
                  stroke="rgba(255,255,255,0.06)"
                  strokeWidth="1"
                />
                <text
                  x={padX - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-zinc-500 font-mono text-[9px]"
                >
                  {tick}
                </text>
              </g>
            );
          })}

          <line
            x1={padX}
            y1={collapseY}
            x2={rankW - 6}
            y2={collapseY}
            stroke="rgba(239,68,68,0.28)"
            strokeWidth="1"
            strokeDasharray="3 3"
          />

          {projectorSeries.length > 0 && (
            <polyline
              fill="none"
              stroke="#71717a"
              strokeWidth="1.25"
              strokeDasharray="4 3"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolyline(
                projectorSeries,
                rankW,
                rankH,
                padX,
                padY,
                0,
                LATENT_DIM,
              )}
            />
          )}

          {compareSeries.length > 0 && (
            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth="1.5"
              strokeOpacity="0.85"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolyline(
                compareSeries,
                rankW,
                rankH,
                padX,
                padY,
                0,
                LATENT_DIM,
              )}
            />
          )}

          {encoderSeries.length > 0 && (
            <polyline
              fill="none"
              stroke="#fafafa"
              strokeWidth="1.75"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolyline(
                encoderSeries,
                rankW,
                rankH,
                padX,
                padY,
                0,
                LATENT_DIM,
              )}
            />
          )}
        </svg>

        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] pt-2 text-[11px] text-zinc-400">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 rounded-full bg-zinc-50" />
              {primaryLabel}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 rounded-full border-t border-dashed border-zinc-400" />
              Projector Z
            </span>
            {compareLatest && (
              <span className="inline-flex items-center gap-1.5 text-amber-300/90">
                <span className="h-0.5 w-3 rounded-full bg-amber-400" />
                {compareLabel} {compareLatest.encoderRank.toFixed(1)}
              </span>
            )}
          </div>
          {latest && (
            <span className="font-mono text-[10px] text-zinc-500 tabular-nums">
              Deficit {latest.sadlDeficit.toFixed(3)}
            </span>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3.5">
        <div className="mb-2 flex items-center justify-between gap-2">
          <span className="text-xs font-medium text-zinc-200">
            World model &amp; policy loss
          </span>
          {latest && (
            <div className="flex items-center gap-2.5 font-mono text-[11px] tabular-nums">
              <span className="text-zinc-200">
                Fwd {latest.fwdLoss.toFixed(3)}
              </span>
              <span className="text-zinc-500">
                Act {latest.goalActionLoss.toFixed(4)}
              </span>
            </div>
          )}
        </div>

        <svg
          viewBox={`0 0 ${lossW} ${lossH}`}
          className="h-[84px] w-full overflow-visible"
          role="img"
          aria-label="World model forward loss and policy action loss"
        >
          {[maxLoss, maxLoss / 2, 0].map((tick, idx) => {
            const y = padY + (idx / 2) * (lossH - padY * 2);
            return (
              <g key={idx}>
                <line
                  x1={padX}
                  y1={y}
                  x2={lossW - 6}
                  y2={y}
                  stroke="rgba(255,255,255,0.06)"
                  strokeWidth="1"
                />
                <text
                  x={padX - 6}
                  y={y + 3}
                  textAnchor="end"
                  className="fill-zinc-500 font-mono text-[9px]"
                >
                  {tick.toFixed(2)}
                </text>
              </g>
            );
          })}

          {goalSeries.length > 0 && (
            <polyline
              fill="none"
              stroke="#71717a"
              strokeWidth="1.25"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolyline(
                goalSeries,
                lossW,
                lossH,
                padX,
                padY,
                0,
                maxLoss,
              )}
            />
          )}

          {fwdSeries.length > 0 && (
            <polyline
              fill="none"
              stroke="#e4e4e7"
              strokeWidth="1.5"
              strokeLinejoin="round"
              strokeLinecap="round"
              points={buildPolyline(
                fwdSeries,
                lossW,
                lossH,
                padX,
                padY,
                0,
                maxLoss,
              )}
            />
          )}
        </svg>

        <div className="mt-1.5 flex items-center justify-between text-[11px] text-zinc-500">
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1.5 text-zinc-300">
              <span className="h-0.5 w-3 rounded-full bg-zinc-200" />
              Forward model
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="h-0.5 w-3 rounded-full bg-zinc-500" />
              Goal policy
            </span>
          </div>
          {latest && (
            <span className="font-mono text-[10px] tabular-nums">
              Epoch {latest.epoch}
            </span>
          )}
        </div>
      </div>
    </div>
  );
}
