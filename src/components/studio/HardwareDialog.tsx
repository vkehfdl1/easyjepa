'use client';

import * as React from 'react';
import {
  Cpu,
  Download,
  OctagonX,
  Plug,
  Unplug,
} from 'lucide-react';
import { LATENT_DIM, type ModelSummary } from '@/lib/contracts';
import { cn } from '@/lib/utils';
import { Button } from '@/components/ui/button';
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog';
import { Switch } from '@/components/ui/switch';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';

export type HardwareDialogTab = 'hardware' | 'export' | 'agent';

export interface GoalAgentSettings {
  baseUrl: string;
  model: string;
  apiKey: string;
}

export interface HardwareDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  activeTab: HardwareDialogTab;
  onTabChange: (tab: HardwareDialogTab) => void;
  serialSupported: boolean;
  hardwareConnected: boolean;
  hardwareStatus: string;
  streamToHardware: boolean;
  onStreamToHardwareChange: (checked: boolean) => void;
  onConnectHardware: () => void;
  onDisconnectHardware: () => void;
  onEmergencyStop: () => void;
  currentJoints: number[];
  taskLabel: string;
  modelSummary: ModelSummary | null;
  regularizerLabel: string;
  encoderRank: number | null;
  onExportLeRobot: () => void;
  goalAgentSettings: GoalAgentSettings;
  onSaveGoalAgentSettings: (settings: GoalAgentSettings) => void;
}

const JOINT_NAMES = [
  'shoulder_pan',
  'shoulder_lift',
  'elbow_flex',
  'wrist_flex',
  'wrist_roll',
  'gripper',
];

function formatParams(count?: number): string {
  if (!count || !Number.isFinite(count)) {
    return '—';
  }
  if (count >= 1_000_000) {
    return `${(count / 1_000_000).toFixed(2)}M`;
  }
  return `${Math.round(count / 1_000)}K`;
}

export function HardwareDialog({
  open,
  onOpenChange,
  activeTab,
  onTabChange,
  serialSupported,
  hardwareConnected,
  hardwareStatus,
  streamToHardware,
  onStreamToHardwareChange,
  onConnectHardware,
  onDisconnectHardware,
  onEmergencyStop,
  currentJoints,
  taskLabel,
  modelSummary,
  regularizerLabel,
  encoderRank,
  onExportLeRobot,
  goalAgentSettings,
  onSaveGoalAgentSettings,
}: HardwareDialogProps) {
  const [draftBaseUrl, setDraftBaseUrl] = React.useState(goalAgentSettings.baseUrl);
  const [draftModel, setDraftModel] = React.useState(goalAgentSettings.model);
  const [draftApiKey, setDraftApiKey] = React.useState(goalAgentSettings.apiKey);
  const [savedNotice, setSavedNotice] = React.useState(false);

  React.useEffect(() => {
    setDraftBaseUrl(goalAgentSettings.baseUrl);
    setDraftModel(goalAgentSettings.model);
    setDraftApiKey(goalAgentSettings.apiKey);
  }, [goalAgentSettings, open]);

  const handleSaveAgent = (event: React.FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    onSaveGoalAgentSettings({
      baseUrl: draftBaseUrl.trim() || 'https://api.openai.com/v1',
      model: draftModel.trim() || 'gpt-4o-mini',
      apiKey: draftApiKey.trim(),
    });
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 1800);
  };

  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-md p-5">
        <DialogHeader>
          <DialogTitle>SO-101 &amp; Integrations</DialogTitle>
          <DialogDescription>
            Connect physical hardware, export LeRobot bundles, or configure an optional LLM goal parser
          </DialogDescription>
        </DialogHeader>

        <Tabs
          value={activeTab}
          onValueChange={(value) => onTabChange(value as HardwareDialogTab)}
          className="gap-4"
        >
          <TabsList className="grid w-full grid-cols-3">
            <TabsTrigger value="hardware">SO-101</TabsTrigger>
            <TabsTrigger value="export">LeRobot</TabsTrigger>
            <TabsTrigger value="agent">Goal Agent</TabsTrigger>
          </TabsList>

          <TabsContent value="hardware" className="space-y-4">
            <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3.5">
              <div className="flex items-center justify-between gap-2">
                <div className="flex items-center gap-2">
                  <span
                    className={cn(
                      'h-2 w-2 rounded-full',
                      hardwareConnected ? 'bg-emerald-400' : 'bg-zinc-600',
                    )}
                  />
                  <span className="text-xs font-medium text-zinc-100">
                    {hardwareConnected ? 'Connected' : 'Disconnected'}
                  </span>
                </div>
                <span className="font-mono text-[11px] text-zinc-500">
                  1 Mbps · STS3215
                </span>
              </div>
              <p className="mt-1.5 text-xs text-zinc-400">{hardwareStatus}</p>
            </div>

            {!serialSupported && (
              <p className="rounded-lg border border-amber-500/20 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                WebSerial requires Chrome or Edge over localhost or HTTPS
              </p>
            )}

            <div className="flex items-center gap-2">
              {hardwareConnected ? (
                <>
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={onDisconnectHardware}
                    className="flex-1"
                  >
                    <Unplug className="h-3.5 w-3.5" />
                    <span>Disconnect</span>
                  </Button>
                  <Button
                    type="button"
                    variant="destructive"
                    size="sm"
                    onClick={onEmergencyStop}
                  >
                    <OctagonX className="h-3.5 w-3.5" />
                    <span>E-Stop</span>
                  </Button>
                </>
              ) : (
                <Button
                  type="button"
                  variant="default"
                  size="sm"
                  disabled={!serialSupported}
                  onClick={onConnectHardware}
                  className="w-full"
                >
                  <Plug className="h-3.5 w-3.5" />
                  <span>Connect Real SO-101</span>
                </Button>
              )}
            </div>

            <label className="flex h-10 cursor-pointer items-center justify-between rounded-xl border border-white/[0.08] bg-zinc-950/60 px-3.5 text-xs text-zinc-200">
              <span>Mirror policy targets to hardware</span>
              <Switch
                checked={streamToHardware}
                disabled={!hardwareConnected}
                onCheckedChange={onStreamToHardwareChange}
              />
            </label>

            <div className="rounded-xl border border-white/[0.08] bg-zinc-950/60 p-3">
              <div className="mb-2 flex items-center justify-between text-[11px] text-zinc-500">
                <span>Live SO-101 joints</span>
                <span className="font-mono">rad</span>
              </div>
              <div className="grid grid-cols-2 gap-x-4 gap-y-1.5 font-mono text-[11px] tabular-nums">
                {JOINT_NAMES.map((jointName, idx) => (
                  <div
                    key={jointName}
                    className="flex items-center justify-between text-zinc-400"
                  >
                    <span className="truncate">{jointName}</span>
                    <span className="text-zinc-100">
                      {(currentJoints[idx] ?? 0).toFixed(2)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </TabsContent>

          <TabsContent value="export" className="space-y-4">
            <div className="grid grid-cols-2 gap-2.5">
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3">
                <div className="text-[11px] text-zinc-500">Active task</div>
                <div className="mt-1 text-sm font-medium text-zinc-100">
                  {taskLabel}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3">
                <div className="text-[11px] text-zinc-500">Parameters</div>
                <div className="mt-1 font-mono text-sm font-medium text-zinc-100 tabular-nums">
                  {formatParams(modelSummary?.parameterCount)}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3">
                <div className="text-[11px] text-zinc-500">Regularizer</div>
                <div className="mt-1 text-sm font-medium text-zinc-100">
                  {regularizerLabel}
                </div>
              </div>
              <div className="rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3">
                <div className="text-[11px] text-zinc-500">Encoder rank H</div>
                <div className="mt-1 font-mono text-sm font-medium text-zinc-100 tabular-nums">
                  {encoderRank !== null ? `${encoderRank.toFixed(1)} / ${LATENT_DIM}` : 'Untrained'}
                </div>
              </div>
            </div>

            <p className="text-xs leading-relaxed text-zinc-400">
              Downloads a LeRobot SO-101 JSON bundle containing MuJoCo task specification, training metrics, and PyTorch INTACT-JEPA checkpoint metadata.
            </p>

            <Button
              type="button"
              variant="default"
              size="sm"
              disabled={!modelSummary?.ready}
              onClick={onExportLeRobot}
              className="w-full"
            >
              <Download className="h-3.5 w-3.5" />
              <span>Export LeRobot Bundle</span>
            </Button>
          </TabsContent>

          <TabsContent value="agent" className="space-y-4">
            <div className="flex items-start gap-2.5 rounded-xl border border-white/[0.08] bg-zinc-950/70 p-3">
              <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-zinc-400" />
              <p className="text-xs leading-relaxed text-zinc-400">
                Local Korean and English goal parsing works without a key. Add an OpenAI-compatible key only if you want open-ended LLM scene generation.
              </p>
            </div>

            <form onSubmit={handleSaveAgent} className="space-y-3">
              <div className="space-y-1">
                <label className="text-xs text-zinc-300" htmlFor="agent-base-url">
                  API base URL
                </label>
                <input
                  id="agent-base-url"
                  type="url"
                  value={draftBaseUrl}
                  onChange={(event) => setDraftBaseUrl(event.target.value)}
                  placeholder="https://api.openai.com/v1"
                  className="h-9 w-full rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-white/25 focus:outline-none"
                />
              </div>

              <div className="space-y-1">
                <label className="text-xs text-zinc-300" htmlFor="agent-model">
                  Model
                </label>
                <input
                  id="agent-model"
                  type="text"
                  value={draftModel}
                  onChange={(event) => setDraftModel(event.target.value)}
                  placeholder="gpt-4o-mini"
                  className="h-9 w-full rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-white/25 focus:outline-none"
                />
              </div>

              <div className="space-y-1">
                <label className="text-xs text-zinc-300" htmlFor="agent-api-key">
                  API key (optional)
                </label>
                <input
                  id="agent-api-key"
                  type="password"
                  value={draftApiKey}
                  onChange={(event) => setDraftApiKey(event.target.value)}
                  placeholder="sk-..."
                  autoComplete="off"
                  className="h-9 w-full rounded-lg border border-white/10 bg-zinc-950 px-3 font-mono text-xs text-zinc-100 placeholder:text-zinc-600 focus:border-white/25 focus:outline-none"
                />
              </div>

              <div className="flex items-center justify-between pt-1">
                <span className="text-xs text-emerald-400">
                  {savedNotice ? 'Saved for this session' : ''}
                </span>
                <div className="flex items-center gap-2">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => {
                      setDraftApiKey('');
                      onSaveGoalAgentSettings({
                        baseUrl: 'https://api.openai.com/v1',
                        model: 'gpt-4o-mini',
                        apiKey: '',
                      });
                    }}
                  >
                    Clear
                  </Button>
                  <Button type="submit" variant="default" size="sm">
                    Save
                  </Button>
                </div>
              </div>
            </form>
          </TabsContent>
        </Tabs>
      </DialogContent>
    </Dialog>
  );
}
