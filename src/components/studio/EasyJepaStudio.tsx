'use client';

import * as React from 'react';
import { Cable, SlidersHorizontal, Terminal } from 'lucide-react';
import {
  LATENT_DIM,
  type ArenaMode,
  type ArenaStatePayload,
  type BenchId,
  type BenchState,
  type ControlMode,
  type EpochMetrics,
  type ModelSummary,
  type RegularizerMode,
  type TaskKind,
  type Vec3,
} from '@/lib/contracts';
import { cn } from '@/lib/utils';
import { engineClient } from '@/lib/engineClient';
import { getHomeJoints } from '@/sim/so101Kinematics';
import {
  StudioViewportRenderer,
  type ViewportOverlayData,
} from '@/sim/studioViewport';
import { synthesizeSceneWithOptionalLLM } from '@/jepa/sceneAgent';
import {
  WebSerialSO101Bridge,
  downloadJsonBundle,
} from '@/jepa/hardwareBridge';
import { Button } from '@/components/ui/button';
import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs';
import {
  CommandDock,
  type TaskPresetOption,
} from '@/components/studio/CommandDock';
import { JepaLabDrawer } from '@/components/studio/JepaLabDrawer';
import {
  HardwareDialog,
  type GoalAgentSettings,
  type HardwareDialogTab,
} from '@/components/studio/HardwareDialog';

const TASK_PRESETS: TaskPresetOption[] = [
  {
    taskKind: 'pick_place',
    label: 'Pick & Place',
    goalText: 'Pick the red cube and place it on the green target pad',
  },
  {
    taskKind: 'stack',
    label: 'Stack',
    goalText: 'Pick the orange cube and stack it cleanly onto the blue cube',
  },
  {
    taskKind: 'push',
    label: 'Push',
    goalText: 'Push the cyan puck across the table into the amber goal zone',
  },
];

interface RolloutStats {
  attempts: number;
  successes: number;
  succeededCurrent: boolean;
  successHoldTicks: number;
  stepCount: number;
  latencyMs: number | null;
  latentDistance: number | null;
}

interface ActiveDragState {
  objectId: string;
  bench: BenchId;
  lastPos: Vec3;
  lastSentMs: number;
  inFlight: boolean;
}

function createEmptyRolloutStats(): RolloutStats {
  return {
    attempts: 0,
    successes: 0,
    succeededCurrent: false,
    successHoldTicks: 0,
    stepCount: 0,
    latencyMs: null,
    latentDistance: null,
  };
}

function formatBackendSubtitle(device: string): string {
  const lower = device.toLowerCase();
  if (lower.includes('mps')) {
    return 'PyTorch MPS';
  }
  if (lower.includes('cuda')) {
    return 'PyTorch CUDA';
  }
  if (lower.includes('cpu')) {
    return 'PyTorch CPU';
  }
  return 'PyTorch MPS';
}

function delayMs(ms: number): Promise<void> {
  return new Promise((resolve) => {
    window.setTimeout(resolve, ms);
  });
}

export function EasyJepaStudio() {
  const viewportContainerRef = React.useRef<HTMLDivElement | null>(null);
  const viewportRef = React.useRef<StudioViewportRenderer | null>(null);
  const hardwareBridgeRef = React.useRef<WebSerialSO101Bridge | null>(null);

  const primaryBenchRef = React.useRef<BenchState | null>(null);
  const leftBenchRef = React.useRef<BenchState | null>(null);
  const primaryOverlayRef = React.useRef<ViewportOverlayData>({});
  const leftOverlayRef = React.useRef<ViewportOverlayData>({});

  const activeDragRef = React.useRef<ActiveDragState | null>(null);
  const isRunningRef = React.useRef(false);
  const isBusyRef = React.useRef(false);
  const arenaModeRef = React.useRef<ArenaMode>('single');
  const controlModeRef = React.useRef<ControlMode>('intact');
  const activeTaskRef = React.useRef<TaskKind>('pick_place');
  const regularizerRef = React.useRef<RegularizerMode>('sadl');
  const streamToHardwareRef = React.useRef(false);
  const labOpenRef = React.useRef(false);
  const rolloutEpochRef = React.useRef(0);
  const abortControllerRef = React.useRef<AbortController | null>(null);

  const primaryRolloutRef = React.useRef<RolloutStats>(createEmptyRolloutStats());
  const leftRolloutRef = React.useRef<RolloutStats>(createEmptyRolloutStats());

  const [engineConnected, setEngineConnected] = React.useState(false);
  const [engineOffline, setEngineOffline] = React.useState(false);
  const [backendLabel, setBackendLabel] = React.useState('PyTorch MPS');
  const [mujocoVersion, setMujocoVersion] = React.useState('');
  const [torchVersion, setTorchVersion] = React.useState('');

  const [arenaMode, setArenaMode] = React.useState<ArenaMode>('single');
  const [controlMode, setControlMode] = React.useState<ControlMode>('intact');
  const [regularizer, setRegularizer] = React.useState<RegularizerMode>('sadl');
  const [activeTaskKind, setActiveTaskKind] = React.useState<TaskKind>('pick_place');
  const [goalPrompt, setGoalPrompt] = React.useState<string>(TASK_PRESETS[0].goalText);

  const [isBusy, setIsBusy] = React.useState(false);
  const [isTraining, setIsTraining] = React.useState(false);
  const [busyLabel, setBusyLabel] = React.useState('');
  const [progress, setProgress] = React.useState<number | null>(null);
  const [isRunning, setIsRunning] = React.useState(false);
  const [statusNotice, setStatusNotice] = React.useState<string | null>(null);

  const [primarySummary, setPrimarySummary] = React.useState<ModelSummary | null>(null);
  const [leftSummary, setLeftSummary] = React.useState<ModelSummary | null>(null);
  const [primaryHistory, setPrimaryHistory] = React.useState<EpochMetrics[]>([]);
  const [vanillaHistory, setVanillaHistory] = React.useState<EpochMetrics[]>([]);

  const [primaryBench, setPrimaryBench] = React.useState<BenchState | null>(null);
  const [leftBench, setLeftBench] = React.useState<BenchState | null>(null);
  const [primaryStats, setPrimaryStats] = React.useState<RolloutStats>(createEmptyRolloutStats());
  const [leftStats, setLeftStats] = React.useState<RolloutStats>(createEmptyRolloutStats());

  const [overheadRgbB64, setOverheadRgbB64] = React.useState<string | null>(null);
  const [wristRgbB64, setWristRgbB64] = React.useState<string | null>(null);
  const [imaginedRgbB64, setImaginedRgbB64] = React.useState<string | null>(null);

  const [showGhostArm, setShowGhostArm] = React.useState(true);
  const [showEnergyFloor, setShowEnergyFloor] = React.useState(true);

  const [labOpen, setLabOpen] = React.useState(false);
  const [dialogOpen, setDialogOpen] = React.useState(false);
  const [dialogTab, setDialogTab] = React.useState<HardwareDialogTab>('hardware');

  const [serialSupported, setSerialSupported] = React.useState(false);
  const [hardwareConnected, setHardwareConnected] = React.useState(false);
  const [hardwareStatus, setHardwareStatus] = React.useState(
    'Ready to pair a Feetech STS3215 SO-101 arm over USB serial',
  );
  const [streamToHardware, setStreamToHardware] = React.useState(false);

  const [goalAgentSettings, setGoalAgentSettings] = React.useState<GoalAgentSettings>({
    baseUrl: 'https://api.openai.com/v1',
    model: 'gpt-4o-mini',
    apiKey: '',
  });

  React.useEffect(() => {
    arenaModeRef.current = arenaMode;
  }, [arenaMode]);

  React.useEffect(() => {
    controlModeRef.current = controlMode;
  }, [controlMode]);

  React.useEffect(() => {
    activeTaskRef.current = activeTaskKind;
  }, [activeTaskKind]);

  React.useEffect(() => {
    regularizerRef.current = regularizer;
  }, [regularizer]);

  React.useEffect(() => {
    streamToHardwareRef.current = streamToHardware;
  }, [streamToHardware]);

  React.useEffect(() => {
    labOpenRef.current = labOpen;
  }, [labOpen]);

  const flashNotice = React.useCallback((message: string) => {
    setStatusNotice(message);
    window.setTimeout(() => {
      setStatusNotice((prev) => (prev === message ? null : prev));
    }, 3200);
  }, []);

  const applyArenaState = React.useCallback(
    (payload: ArenaStatePayload, snap = false) => {
      primaryBenchRef.current = payload.primary;
      setPrimaryBench(payload.primary);
      if (payload.left) {
        leftBenchRef.current = payload.left;
        setLeftBench(payload.left);
      }
      if (payload.primarySummary) {
        setPrimarySummary(payload.primarySummary);
      }
      if (payload.leftSummary) {
        setLeftSummary(payload.leftSummary);
      }
      if (snap) {
        viewportRef.current?.snapBenchInterpolation();
      }
    },
    [],
  );

  const clearViewportOverlays = React.useCallback(() => {
    primaryOverlayRef.current = {};
    leftOverlayRef.current = {};
    viewportRef.current?.clearOverlays('primary');
    viewportRef.current?.clearOverlays('secondary');
  }, []);

  const stopRollout = React.useCallback(() => {
    rolloutEpochRef.current += 1;
    isRunningRef.current = false;
    setIsRunning(false);
  }, []);

  const loadCheckpointsForMode = React.useCallback(
    async (taskKind: TaskKind, mode: ArenaMode, reg: RegularizerMode) => {
      const targetReg: RegularizerMode = mode === 'compare' ? 'sadl' : reg;
      const primaryRes = await engineClient.loadPolicy({
        taskKind,
        regularizer: targetReg,
        bench: 'primary',
      });
      setPrimarySummary(primaryRes.summary);
      setPrimaryHistory(primaryRes.metrics);

      if (mode === 'compare') {
        const leftRes = await engineClient.loadPolicy({
          taskKind,
          regularizer: 'vanilla',
          bench: 'left',
        });
        setLeftSummary(leftRes.summary);
        setVanillaHistory(leftRes.metrics);
      }
    },
    [],
  );

  const runRolloutLoop = React.useCallback((epochToken: number) => {
    const stepOnce = async () => {
      while (isRunningRef.current && rolloutEpochRef.current === epochToken) {
        if (isBusyRef.current) {
          await delayMs(60);
          continue;
        }
        const t0 = performance.now();
        const mode = arenaModeRef.current;
        const pStats = primaryRolloutRef.current;
        const lStats = leftRolloutRef.current;

        const includeEnergyGrid =
          pStats.stepCount % 3 === 0 || !primaryOverlayRef.current.energyGrid;
        const includeVision =
          labOpenRef.current || pStats.stepCount < 2 || pStats.stepCount % 4 === 0;

        try {
          const res = await engineClient.stepPolicy({
            controlMode: controlModeRef.current,
            includeEnergyGrid,
            includeVision,
            bench: mode === 'compare' ? 'both' : 'primary',
          });

          if (!isRunningRef.current || rolloutEpochRef.current !== epochToken) {
            return;
          }

          const pStep = res.primary;
          primaryBenchRef.current = pStep.bench;
          setPrimaryBench(pStep.bench);
          primaryOverlayRef.current = {
            predictedFutureJoints: pStep.predictedFutureJoints,
            cemCandidateSequences: pStep.cemCandidateSequences,
            energyGrid: pStep.energyGrid ?? primaryOverlayRef.current.energyGrid,
          };

          if (pStep.overheadRgbB64) {
            setOverheadRgbB64(pStep.overheadRgbB64);
          }
          if (pStep.wristRgbB64) {
            setWristRgbB64(pStep.wristRgbB64);
          }
          if (pStep.imaginedRgbB64) {
            setImaginedRgbB64(pStep.imaginedRgbB64);
          }

          if (streamToHardwareRef.current && hardwareBridgeRef.current?.isConnected()) {
            void hardwareBridgeRef.current.sendJointTargets(pStep.bench.joints);
          }

          pStats.stepCount += 1;
          pStats.latencyMs = pStep.latencyMs;
          pStats.latentDistance = pStep.latentDistance;
          if (pStep.bench.success) {
            pStats.successHoldTicks += 1;
            if (!pStats.succeededCurrent && pStats.successHoldTicks >= 3) {
              pStats.succeededCurrent = true;
              pStats.successes += 1;
            }
          } else {
            pStats.successHoldTicks = 0;
            if (pStats.succeededCurrent) {
              pStats.succeededCurrent = false;
              pStats.attempts += 1;
            }
          }
          setPrimaryStats({ ...pStats });

          if (mode === 'compare' && res.left) {
            const lStep = res.left;
            leftBenchRef.current = lStep.bench;
            setLeftBench(lStep.bench);
            leftOverlayRef.current = {
              predictedFutureJoints: lStep.predictedFutureJoints,
              cemCandidateSequences: lStep.cemCandidateSequences,
              energyGrid: lStep.energyGrid ?? leftOverlayRef.current.energyGrid,
            };

            lStats.stepCount += 1;
            lStats.latencyMs = lStep.latencyMs;
            lStats.latentDistance = lStep.latentDistance;
            if (lStep.bench.success) {
              lStats.successHoldTicks += 1;
              if (!lStats.succeededCurrent && lStats.successHoldTicks >= 3) {
                lStats.succeededCurrent = true;
                lStats.successes += 1;
              }
            } else {
              lStats.successHoldTicks = 0;
              if (lStats.succeededCurrent) {
                lStats.succeededCurrent = false;
                lStats.attempts += 1;
              }
            }
            setLeftStats({ ...lStats });
          }

          const elapsed = performance.now() - t0;
          const settled =
            mode === 'single'
              ? pStats.succeededCurrent && pStats.successHoldTicks > 14
              : pStats.succeededCurrent && pStats.successHoldTicks > 20 && lStats.stepCount > 90;
          const targetCadenceMs = settled ? 120 : 36;
          await delayMs(Math.max(4, targetCadenceMs - elapsed));
        } catch {
          if (!isRunningRef.current || rolloutEpochRef.current !== epochToken) {
            return;
          }
          await delayMs(200);
        }
      }
    };

    void stepOnce();
  }, []);

  const startRollout = React.useCallback(
    (resetCounts = false) => {
      const nextEpoch = rolloutEpochRef.current + 1;
      rolloutEpochRef.current = nextEpoch;

      if (resetCounts) {
        primaryRolloutRef.current = {
          ...createEmptyRolloutStats(),
          attempts: 1,
        };
        leftRolloutRef.current = {
          ...createEmptyRolloutStats(),
          attempts: 1,
        };
      } else {
        primaryRolloutRef.current = {
          ...primaryRolloutRef.current,
          attempts: primaryRolloutRef.current.attempts + 1,
          succeededCurrent: false,
          successHoldTicks: 0,
          stepCount: 0,
        };
        leftRolloutRef.current = {
          ...leftRolloutRef.current,
          attempts: leftRolloutRef.current.attempts + 1,
          succeededCurrent: false,
          successHoldTicks: 0,
          stepCount: 0,
        };
      }
      setPrimaryStats({ ...primaryRolloutRef.current });
      setLeftStats({ ...leftRolloutRef.current });

      isRunningRef.current = true;
      setIsRunning(true);
      runRolloutLoop(nextEpoch);
    },
    [runRolloutLoop],
  );

  const connectAndInitialize = React.useCallback(async () => {
    setEngineOffline(false);
    isBusyRef.current = true;
    setIsBusy(true);
    setBusyLabel('Connecting');

    try {
      let health = null;
      for (let attempt = 0; attempt < 8; attempt += 1) {
        try {
          health = await engineClient.getHealth();
          break;
        } catch {
          await delayMs(500);
        }
      }

      if (!health || !health.ok) {
        setEngineConnected(false);
        setEngineOffline(true);
        return;
      }

      setEngineConnected(true);
      setEngineOffline(false);
      setBackendLabel(formatBackendSubtitle(health.device));
      setMujocoVersion(health.mujocoVersion);
      setTorchVersion(health.torchVersion);

      const task = activeTaskRef.current;
      const mode = arenaModeRef.current;
      const reg = regularizerRef.current;
      const preset = TASK_PRESETS.find((p) => p.taskKind === task) ?? TASK_PRESETS[0];

      const initRes = await engineClient.initScene({
        taskKind: task,
        goalText: preset.goalText,
        arenaMode: mode,
        randomize: true,
        jitterScale: mode === 'compare' ? 0.85 : 0.65,
      });
      applyArenaState(initRes.state, true);
      await loadCheckpointsForMode(task, mode, reg);
    } catch {
      setEngineConnected(false);
      setEngineOffline(true);
    } finally {
      isBusyRef.current = false;
      setIsBusy(false);
      setBusyLabel('');
    }
  }, [applyArenaState, loadCheckpointsForMode]);

  React.useEffect(() => {
    let cancelled = false;
    let rafId = 0;

    setSerialSupported(WebSerialSO101Bridge.isSupported());
    hardwareBridgeRef.current = new WebSerialSO101Bridge();

    if (viewportContainerRef.current) {
      const viewport = new StudioViewportRenderer(viewportContainerRef.current, {
        onObjectGrabStart: (objectId, bench) => {
          const benchId: BenchId = bench === 'secondary' ? 'left' : 'primary';
          const sourceBench =
            benchId === 'left' ? leftBenchRef.current : primaryBenchRef.current;
          const found = sourceBench?.objects.find((o) => o.id === objectId);
          const initialPos: Vec3 = found
            ? { ...found.position }
            : { x: 0, y: 0.03, z: 0.16 };
          activeDragRef.current = {
            objectId,
            bench: benchId,
            lastPos: initialPos,
            lastSentMs: performance.now(),
            inFlight: false,
          };
          void engineClient
            .updateObject({
              objectId,
              position: initialPos,
              grabbed: true,
              bench: benchId,
            })
            .then((res) => applyArenaState(res.state, false))
            .catch(() => {
            });
        },
        onObjectGrabMove: (point, bench) => {
          const drag = activeDragRef.current;
          if (!drag) {
            return;
          }
          const benchId: BenchId = bench === 'secondary' ? 'left' : 'primary';
          drag.lastPos = point;
          drag.bench = benchId;
          const now = performance.now();
          if (drag.inFlight || now - drag.lastSentMs < 32) {
            return;
          }
          drag.inFlight = true;
          drag.lastSentMs = now;
          void engineClient
            .updateObject({
              objectId: drag.objectId,
              position: point,
              grabbed: true,
              bench: benchId,
            })
            .then((res) => applyArenaState(res.state, false))
            .catch(() => {
            })
            .finally(() => {
              if (activeDragRef.current === drag) {
                drag.inFlight = false;
              }
            });
        },
        onObjectGrabEnd: (throwVel, bench, lastPoint) => {
          const drag = activeDragRef.current;
          activeDragRef.current = null;
          if (!drag) {
            return;
          }
          const benchId: BenchId = bench === 'secondary' ? 'left' : 'primary';
          const releasePos = lastPoint ?? drag.lastPos;
          void engineClient
            .updateObject({
              objectId: drag.objectId,
              position: releasePos,
              velocity: throwVel,
              grabbed: false,
              bench: benchId,
            })
            .then((res) => applyArenaState(res.state, false))
            .catch(() => {
            });
        },
        onTableClick: (point, bench) => {
          if (isBusyRef.current) {
            return;
          }
          const benchId: BenchId = bench === 'secondary' ? 'left' : 'primary';
          if (arenaModeRef.current === 'compare') {
            void Promise.all([
              engineClient.setGoal({ x: point.x, z: point.z, bench: 'primary' }),
              engineClient.setGoal({ x: point.x, z: point.z, bench: 'left' }),
            ])
              .then(([, second]) => {
                applyArenaState(second.state, false);
                flashNotice('Goal pad relocated');
              })
              .catch(() => {
              });
          } else {
            void engineClient
              .setGoal({ x: point.x, z: point.z, bench: benchId })
              .then((res) => {
                applyArenaState(res.state, false);
                flashNotice('Goal pad relocated');
              })
              .catch(() => {
              });
          }
        },
      });

      viewport.setArenaMode('single');
      viewport.setCompareLabels('Vanilla JEPA', 'INTACT + SADL');
      viewport.setOverlayOptions({
        showGhostArm: true,
        showEnergyHeatmap: true,
      });
      viewportRef.current = viewport;
    }

    const animate = () => {
      if (cancelled) {
        return;
      }
      const vp = viewportRef.current;
      const pBench = primaryBenchRef.current;
      if (vp && pBench) {
        if (arenaModeRef.current === 'compare' && leftBenchRef.current) {
          vp.renderBenchStates(
            pBench,
            leftBenchRef.current,
            primaryOverlayRef.current,
            leftOverlayRef.current,
          );
        } else {
          vp.renderBenchStates(
            pBench,
            undefined,
            primaryOverlayRef.current,
            undefined,
          );
        }
      }
      rafId = window.requestAnimationFrame(animate);
    };

    rafId = window.requestAnimationFrame(animate);
    void connectAndInitialize();

    return () => {
      cancelled = true;
      rolloutEpochRef.current += 1;
      isRunningRef.current = false;
      if (rafId) {
        window.cancelAnimationFrame(rafId);
      }
      abortControllerRef.current?.abort();
      viewportRef.current?.dispose();
      void hardwareBridgeRef.current?.disconnect();
    };
  }, [applyArenaState, connectAndInitialize, flashNotice]);

  React.useEffect(() => {
    viewportRef.current?.setOverlayOptions({
      showGhostArm,
      showEnergyHeatmap: showEnergyFloor,
    });
  }, [showGhostArm, showEnergyFloor]);

  const handleSelectTask = React.useCallback(
    async (taskKind: TaskKind, customGoalText?: string) => {
      if (isBusyRef.current) {
        return;
      }
      stopRollout();
      clearViewportOverlays();
      const preset = TASK_PRESETS.find((p) => p.taskKind === taskKind) ?? TASK_PRESETS[0];
      const nextGoalText = customGoalText?.trim() || preset.goalText;

      setActiveTaskKind(taskKind);
      activeTaskRef.current = taskKind;
      setGoalPrompt(nextGoalText);
      primaryRolloutRef.current = createEmptyRolloutStats();
      leftRolloutRef.current = createEmptyRolloutStats();
      setPrimaryStats(createEmptyRolloutStats());
      setLeftStats(createEmptyRolloutStats());
      setImaginedRgbB64(null);

      isBusyRef.current = true;
      setIsBusy(true);
      setBusyLabel('Loading');

      try {
        const mode = arenaModeRef.current;
        const initRes = await engineClient.initScene({
          taskKind,
          goalText: nextGoalText,
          arenaMode: mode,
          randomize: true,
          jitterScale: mode === 'compare' ? 0.85 : 0.65,
        });
        applyArenaState(initRes.state, true);
        await loadCheckpointsForMode(taskKind, mode, regularizerRef.current);
      } catch {
        flashNotice('Failed to load task scene');
      } finally {
        isBusyRef.current = false;
        setIsBusy(false);
        setBusyLabel('');
      }
    },
    [applyArenaState, clearViewportOverlays, flashNotice, loadCheckpointsForMode, stopRollout],
  );

  const handleSubmitGoalPrompt = React.useCallback(async () => {
    if (isBusyRef.current) {
      return;
    }
    const trimmed = goalPrompt.trim();
    if (!trimmed) {
      return;
    }
    stopRollout();
    isBusyRef.current = true;
    setIsBusy(true);
    setBusyLabel('Parsing');

    try {
      const result = await synthesizeSceneWithOptionalLLM(trimmed, goalAgentSettings);
      const taskKind = result.spec.taskKind;
      setActiveTaskKind(taskKind);
      activeTaskRef.current = taskKind;
      setGoalPrompt(trimmed);
      clearViewportOverlays();

      const mode = arenaModeRef.current;
      const initRes = await engineClient.initScene({
        taskKind,
        goalText: trimmed,
        arenaMode: mode,
        randomize: true,
        jitterScale: mode === 'compare' ? 0.85 : 0.65,
      });
      applyArenaState(initRes.state, true);
      await loadCheckpointsForMode(taskKind, mode, regularizerRef.current);
      flashNotice(result.spec.name);
    } catch {
      flashNotice('Goal update failed');
    } finally {
      isBusyRef.current = false;
      setIsBusy(false);
      setBusyLabel('');
    }
  }, [
    applyArenaState,
    clearViewportOverlays,
    flashNotice,
    goalAgentSettings,
    goalPrompt,
    loadCheckpointsForMode,
    stopRollout,
  ]);

  const handleArenaModeChange = React.useCallback(
    async (nextMode: string) => {
      if (isBusyRef.current) {
        return;
      }
      const typedMode: ArenaMode = nextMode === 'compare' ? 'compare' : 'single';
      if (typedMode === arenaModeRef.current) {
        return;
      }
      stopRollout();
      clearViewportOverlays();
      setArenaMode(typedMode);
      arenaModeRef.current = typedMode;
      viewportRef.current?.setArenaMode(typedMode);
      viewportRef.current?.setCompareLabels('Vanilla JEPA', 'INTACT + SADL');

      if (typedMode === 'compare' && regularizerRef.current !== 'sadl') {
        setRegularizer('sadl');
        regularizerRef.current = 'sadl';
      }

      primaryRolloutRef.current = createEmptyRolloutStats();
      leftRolloutRef.current = createEmptyRolloutStats();
      setPrimaryStats(createEmptyRolloutStats());
      setLeftStats(createEmptyRolloutStats());

      isBusyRef.current = true;
      setIsBusy(true);
      setBusyLabel('Switching');

      try {
        const initRes = await engineClient.initScene({
          taskKind: activeTaskRef.current,
          goalText: goalPrompt,
          arenaMode: typedMode,
          randomize: true,
          jitterScale: typedMode === 'compare' ? 0.85 : 0.65,
        });
        applyArenaState(initRes.state, true);
        if (typedMode === 'compare') {
          const resetRes = await engineClient.resetScene({
            randomize: true,
            jitterScale: 0.85,
            identicalCompare: true,
          });
          applyArenaState(resetRes.state, true);
        }
        await loadCheckpointsForMode(
          activeTaskRef.current,
          typedMode,
          typedMode === 'compare' ? 'sadl' : regularizerRef.current,
        );
      } catch {
        flashNotice('Mode switch failed');
      } finally {
        isBusyRef.current = false;
        setIsBusy(false);
        setBusyLabel('');
      }
    },
    [
      applyArenaState,
      clearViewportOverlays,
      flashNotice,
      goalPrompt,
      loadCheckpointsForMode,
      stopRollout,
    ],
  );

  const handleRunToggle = React.useCallback(async () => {
    if (isBusyRef.current) {
      return;
    }
    if (isRunningRef.current) {
      stopRollout();
      return;
    }

    const mode = arenaModeRef.current;
    const needsReset =
      Boolean(primaryBenchRef.current?.success) ||
      (mode === 'compare' && Boolean(leftBenchRef.current?.success));

    if (needsReset) {
      try {
        clearViewportOverlays();
        const resetRes = await engineClient.resetScene({
          randomize: true,
          jitterScale: mode === 'compare' ? 0.85 : 0.72,
          identicalCompare: mode === 'compare',
        });
        applyArenaState(resetRes.state, true);
      } catch {
      }
    }

    startRollout(false);
  }, [applyArenaState, clearViewportOverlays, startRollout, stopRollout]);

  const handleTrainAction = React.useCallback(async () => {
    if (isBusyRef.current) {
      return;
    }
    stopRollout();
    clearViewportOverlays();
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    const mode = arenaModeRef.current;
    const reg: RegularizerMode = mode === 'compare' ? 'sadl' : regularizerRef.current;

    isBusyRef.current = true;
    setIsBusy(true);
    setIsTraining(true);
    setBusyLabel('Demos');
    setProgress(0.03);
    setPrimaryHistory([]);
    if (mode === 'compare') {
      setVanillaHistory([]);
    }

    let wasStopped = false;

    try {
      const done = await engineClient.streamTrain(
        {
          taskKind: activeTaskRef.current,
          regularizer: reg,
          compareVanilla: mode === 'compare',
        },
        {
          onStage: (ev) => {
            if (ev.current !== undefined && ev.total !== undefined) {
              setBusyLabel(`${ev.stage} ${ev.current}/${ev.total}`);
            } else {
              setBusyLabel(ev.message || ev.stage);
            }
            if (ev.progress !== undefined) {
              setProgress(ev.progress);
            }
          },
          onEpoch: (ev) => {
            const isLeft = ev.bench === 'left' || (mode === 'compare' && ev.regularizer === 'vanilla');
            if (isLeft) {
              setVanillaHistory((prev) => [...prev, ev.metrics]);
              setBusyLabel(`Vanilla ${ev.epoch}/${ev.totalEpochs}`);
            } else {
              setPrimaryHistory((prev) => [...prev, ev.metrics]);
              const tag = mode === 'compare' ? 'SADL' : 'MPS';
              setBusyLabel(`${tag} ${ev.epoch}/${ev.totalEpochs}`);
            }
            if (ev.progress !== undefined) {
              setProgress(ev.progress);
            } else if (ev.totalEpochs > 0) {
              setProgress(ev.epoch / ev.totalEpochs);
            }
          },
          onDone: (ev) => {
            wasStopped = Boolean(ev.stopped);
            if (ev.primarySummary) {
              setPrimarySummary(ev.primarySummary);
            }
            if (ev.leftSummary) {
              setLeftSummary(ev.leftSummary);
            }
            if (ev.metrics && ev.metrics.length > 0) {
              setPrimaryHistory(ev.metrics);
            }
            if (ev.leftMetrics && ev.leftMetrics.length > 0) {
              setVanillaHistory(ev.leftMetrics);
            }
            if (ev.state) {
              applyArenaState(ev.state, true);
            }
          },
          onError: (msg) => {
            flashNotice(msg);
          },
        },
        controller.signal,
      );

      if (done && !wasStopped && !controller.signal.aborted) {
        const resetRes = await engineClient.resetScene({
          randomize: true,
          jitterScale: mode === 'compare' ? 0.85 : 0.72,
          identicalCompare: mode === 'compare',
        });
        applyArenaState(resetRes.state, true);
        isBusyRef.current = false;
        setIsBusy(false);
        setIsTraining(false);
        setBusyLabel('');
        setProgress(null);
        startRollout(true);
        return;
      }
    } catch (error) {
      if (!(error instanceof Error && error.name === 'AbortError')) {
        flashNotice('Training interrupted');
      }
    } finally {
      isBusyRef.current = false;
      setIsBusy(false);
      setIsTraining(false);
      setBusyLabel('');
      setProgress(null);
    }
  }, [applyArenaState, clearViewportOverlays, flashNotice, startRollout, stopRollout]);

  const handleStopTraining = React.useCallback(async () => {
    try {
      await engineClient.stopTraining();
    } catch {
    }
    abortControllerRef.current?.abort();
  }, []);

  const handleFixAndLearn = React.useCallback(async () => {
    if (isBusyRef.current) {
      return;
    }
    stopRollout();
    abortControllerRef.current?.abort();
    const controller = new AbortController();
    abortControllerRef.current = controller;

    isBusyRef.current = true;
    setIsBusy(true);
    setBusyLabel('Recovering');
    setProgress(0.1);

    try {
      await engineClient.streamDagger(
        { epochs: 20 },
        {
          onProgress: (ev) => {
            if (ev.epoch !== undefined && ev.totalEpochs !== undefined) {
              setBusyLabel(`DAgger ${ev.epoch}/${ev.totalEpochs}`);
            } else if (ev.message) {
              setBusyLabel(ev.message);
            }
            if (ev.metrics) {
              setPrimaryHistory((prev) => [...prev, ev.metrics as EpochMetrics]);
            }
            if (ev.progress !== undefined) {
              setProgress(ev.progress);
            }
          },
          onDone: (ev) => {
            if (ev.summary) {
              setPrimarySummary(ev.summary);
            }
            if (ev.metrics && ev.metrics.length > 0) {
              setPrimaryHistory(ev.metrics);
            }
            if (ev.state) {
              applyArenaState(ev.state, false);
            }
          },
          onError: (msg) => {
            flashNotice(msg);
          },
        },
        controller.signal,
      );

      if (!controller.signal.aborted) {
        flashNotice('Recovery learned on MPS');
        isBusyRef.current = false;
        setIsBusy(false);
        setBusyLabel('');
        setProgress(null);
        startRollout(false);
        return;
      }
    } catch (error) {
      if (!(error instanceof Error && error.name === 'AbortError')) {
        flashNotice('DAgger recovery failed');
      }
    } finally {
      isBusyRef.current = false;
      setIsBusy(false);
      setBusyLabel('');
      setProgress(null);
    }
  }, [applyArenaState, flashNotice, startRollout, stopRollout]);

  const handleResetScene = React.useCallback(async () => {
    if (isBusyRef.current) {
      return;
    }
    stopRollout();
    clearViewportOverlays();
    const mode = arenaModeRef.current;

    try {
      const resetRes = await engineClient.resetScene({
        randomize: true,
        jitterScale: mode === 'compare' ? 0.85 : 0.72,
        identicalCompare: mode === 'compare',
      });
      applyArenaState(resetRes.state, true);
    } catch {
      flashNotice('Reset failed');
    }
  }, [applyArenaState, clearViewportOverlays, flashNotice, stopRollout]);

  const handleRegularizerChange = React.useCallback(
    async (nextMode: RegularizerMode) => {
      if (isBusyRef.current || nextMode === regularizerRef.current) {
        return;
      }
      stopRollout();
      clearViewportOverlays();
      setRegularizer(nextMode);
      regularizerRef.current = nextMode;

      isBusyRef.current = true;
      setIsBusy(true);
      setBusyLabel('Loading');

      try {
        const res = await engineClient.loadPolicy({
          taskKind: activeTaskRef.current,
          regularizer: nextMode,
          bench: 'primary',
        });
        setPrimarySummary(res.summary);
        setPrimaryHistory(res.metrics);
        if (!res.loaded) {
          flashNotice(`No saved ${nextMode.toUpperCase()} checkpoint — click Train (MPS)`);
        }
      } catch {
        setPrimaryHistory([]);
      } finally {
        isBusyRef.current = false;
        setIsBusy(false);
        setBusyLabel('');
      }
    },
    [clearViewportOverlays, flashNotice, stopRollout],
  );

  const handleConnectHardware = React.useCallback(async () => {
    const bridge = hardwareBridgeRef.current;
    if (!bridge) {
      return;
    }
    try {
      const status = await bridge.connect();
      setHardwareConnected(status.connected);
      setHardwareStatus(
        status.connected
          ? 'SO-101 connected at 1,000,000 baud with torque enabled'
          : 'Connection closed',
      );
    } catch (error) {
      setHardwareConnected(false);
      setHardwareStatus(
        error instanceof Error ? error.message : 'Unable to open serial port',
      );
    }
  }, []);

  const handleDisconnectHardware = React.useCallback(async () => {
    const bridge = hardwareBridgeRef.current;
    if (!bridge) {
      return;
    }
    setStreamToHardware(false);
    await bridge.disconnect();
    setHardwareConnected(false);
    setHardwareStatus('Disconnected from SO-101 hardware');
  }, []);

  const handleEmergencyStop = React.useCallback(async () => {
    const bridge = hardwareBridgeRef.current;
    stopRollout();
    setStreamToHardware(false);
    if (bridge) {
      await bridge.emergencyStop();
      setHardwareStatus('Emergency stop engaged and servo torque disabled');
    }
  }, [stopRollout]);

  const handleExportLeRobot = React.useCallback(async () => {
    try {
      const bundle = await engineClient.exportLeRobotBundle(activeTaskRef.current);
      downloadJsonBundle(
        bundle,
        `easyjepa-${activeTaskRef.current}-${regularizerRef.current}.json`,
      );
      flashNotice('LeRobot bundle downloaded');
    } catch {
      flashNotice('Export failed');
    }
  }, [flashNotice]);

  const latestPrimaryMetrics =
    primaryHistory.length > 0
      ? primaryHistory[primaryHistory.length - 1]
      : primarySummary?.latestMetrics ?? null;
  const latestVanillaMetrics =
    vanillaHistory.length > 0
      ? vanillaHistory[vanillaHistory.length - 1]
      : leftSummary?.latestMetrics ?? null;

  const isPolicyReady =
    arenaMode === 'compare'
      ? Boolean(primarySummary?.ready && leftSummary?.ready)
      : Boolean(primarySummary?.ready);

  const activeTaskLabel =
    TASK_PRESETS.find((p) => p.taskKind === activeTaskKind)?.label ?? 'Pick & Place';

  const singleStatusText = engineOffline
    ? 'Engine offline'
    : isBusy
      ? busyLabel || 'Working'
      : primaryBench?.success
        ? 'Goal reached'
        : isRunning
          ? `${controlMode.toUpperCase()} ${primaryStats.latencyMs !== null ? `${primaryStats.latencyMs.toFixed(1)}ms` : '...'}`
          : statusNotice
            ? statusNotice
            : primarySummary?.ready
              ? 'Checkpoint ready'
              : engineConnected
                ? 'Ready to train'
                : 'Connecting';

  const singleDotColor = engineOffline
    ? 'bg-red-400'
    : isBusy
      ? 'bg-zinc-100'
      : primaryBench?.success
        ? 'bg-emerald-400'
        : isRunning
          ? 'bg-zinc-100'
          : primarySummary?.ready
            ? 'bg-emerald-400/80'
            : 'bg-zinc-500';

  return (
    <main className="relative h-screen w-screen overflow-hidden bg-[#09090b] text-zinc-100">
      <div
        ref={viewportContainerRef}
        className="absolute inset-0 h-full w-full"
        aria-label="SO-101 3D MuJoCo studio viewport"
      />

      <header className="pointer-events-none fixed inset-x-0 top-0 z-30 h-14 bg-gradient-to-b from-[#09090b]/85 via-[#09090b]/40 to-transparent">
        <div className="flex h-12 items-center justify-between gap-4 px-4">
          <div className="pointer-events-auto flex items-baseline gap-2.5">
            <span className="text-sm font-medium tracking-tight text-zinc-50">
              easyJEPA
            </span>
            <span className="hidden font-mono text-[11px] text-zinc-500 sm:inline">
              SO-101 · MuJoCo · {backendLabel}
            </span>
          </div>

          <div className="pointer-events-auto">
            <Tabs value={arenaMode} onValueChange={(v) => void handleArenaModeChange(v)}>
              <TabsList className="h-8 border-white/10 bg-[#111113]/85 backdrop-blur-md">
                <TabsTrigger value="single" disabled={isBusy}>
                  Single Studio
                </TabsTrigger>
                <TabsTrigger value="compare" disabled={isBusy}>
                  Compare: Vanilla vs SADL
                </TabsTrigger>
              </TabsList>
            </Tabs>
          </div>

          <div className="pointer-events-auto flex items-center gap-1">
            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => setLabOpen(true)}
              className="h-8 px-2.5 text-xs text-zinc-300 hover:bg-white/[0.07] hover:text-zinc-50"
            >
              <SlidersHorizontal className="h-3.5 w-3.5 text-zinc-400" />
              <span>Lab</span>
            </Button>

            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => {
                setDialogTab('hardware');
                setDialogOpen(true);
              }}
              className="h-8 px-2.5 text-xs text-zinc-300 hover:bg-white/[0.07] hover:text-zinc-50"
            >
              <Cable className="h-3.5 w-3.5 text-zinc-400" />
              <span>SO-101</span>
              {hardwareConnected && (
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
              )}
            </Button>

            <Button
              type="button"
              variant="ghost"
              size="sm"
              onClick={() => {
                setDialogTab('agent');
                setDialogOpen(true);
              }}
              className="h-8 px-2.5 text-xs text-zinc-300 hover:bg-white/[0.07] hover:text-zinc-50"
            >
              <Terminal className="h-3.5 w-3.5 text-zinc-400" />
              <span>Goal Agent</span>
            </Button>
          </div>
        </div>
      </header>

      {arenaMode === 'single' ? (
        <div className="pointer-events-none fixed left-4 top-14 z-20 flex items-center gap-2">
          <div className="inline-flex items-center gap-3 rounded-full border border-white/10 bg-[#111113]/82 px-3.5 py-1.5 text-xs backdrop-blur-md">
            <span className="inline-flex items-center gap-2 font-medium text-zinc-100 tabular-nums">
              <span className={cn('h-1.5 w-1.5 rounded-full', singleDotColor)} />
              <span>{singleStatusText}</span>
            </span>

            <span className="h-3 w-px bg-white/10" />

            <span
              className={cn(
                'font-mono text-[11px] tabular-nums',
                latestPrimaryMetrics?.collapseWarning
                  ? 'text-amber-300'
                  : 'text-zinc-300',
              )}
            >
              Rank{' '}
              {latestPrimaryMetrics
                ? latestPrimaryMetrics.encoderRank.toFixed(1)
                : '—'}
              /{LATENT_DIM}
            </span>

            <span className="h-3 w-px bg-white/10" />

            <span
              className={cn(
                'font-mono text-[11px] tabular-nums',
                primaryBench?.success ? 'text-emerald-300' : 'text-zinc-400',
              )}
            >
              Success {primaryStats.successes}/
              {Math.max(primaryStats.attempts, primaryStats.successes)}
            </span>
          </div>

          {engineOffline && (
            <Button
              type="button"
              variant="secondary"
              size="xs"
              onClick={() => void connectAndInitialize()}
              className="pointer-events-auto h-7 rounded-full"
            >
              Retry engine
            </Button>
          )}
        </div>
      ) : (
        <div className="pointer-events-none fixed inset-x-0 top-14 z-20 mx-auto grid max-w-4xl grid-cols-2 gap-6 px-6">
          <div className="flex justify-center">
            <div className="inline-flex items-center gap-3 rounded-full border border-white/10 bg-[#111113]/82 px-3.5 py-1.5 text-xs backdrop-blur-md">
              <span className="inline-flex items-center gap-2 font-medium text-zinc-200">
                <span
                  className={cn(
                    'h-1.5 w-1.5 rounded-full',
                    leftBench?.success
                      ? 'bg-emerald-400'
                      : latestVanillaMetrics?.collapseWarning
                        ? 'bg-amber-400'
                        : 'bg-zinc-500',
                  )}
                />
                <span>Vanilla JEPA</span>
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span
                className={cn(
                  'font-mono text-[11px] tabular-nums',
                  latestVanillaMetrics?.collapseWarning
                    ? 'text-amber-300'
                    : 'text-zinc-400',
                )}
              >
                Rank H{' '}
                {latestVanillaMetrics
                  ? latestVanillaMetrics.encoderRank.toFixed(1)
                  : '—'}
                /{LATENT_DIM}
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span
                className={cn(
                  'font-mono text-[11px] tabular-nums',
                  leftBench?.success ? 'text-emerald-300' : 'text-zinc-400',
                )}
              >
                Success {leftStats.successes}/
                {Math.max(leftStats.attempts, leftStats.successes)}
              </span>
            </div>
          </div>

          <div className="flex justify-center">
            <div className="inline-flex items-center gap-3 rounded-full border border-white/10 bg-[#111113]/82 px-3.5 py-1.5 text-xs backdrop-blur-md">
              <span className="inline-flex items-center gap-2 font-medium text-zinc-50">
                <span
                  className={cn(
                    'h-1.5 w-1.5 rounded-full',
                    primaryBench?.success
                      ? 'bg-emerald-400'
                      : isRunning
                        ? 'bg-zinc-100'
                        : 'bg-emerald-400/80',
                  )}
                />
                <span>INTACT + SADL</span>
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span className="font-mono text-[11px] text-zinc-200 tabular-nums">
                Rank H{' '}
                {latestPrimaryMetrics
                  ? latestPrimaryMetrics.encoderRank.toFixed(1)
                  : '—'}
                /{LATENT_DIM}
              </span>
              <span className="h-3 w-px bg-white/10" />
              <span
                className={cn(
                  'font-mono text-[11px] tabular-nums',
                  primaryBench?.success ? 'text-emerald-300' : 'text-zinc-400',
                )}
              >
                Success {primaryStats.successes}/
                {Math.max(primaryStats.attempts, primaryStats.successes)}
              </span>
            </div>
          </div>
        </div>
      )}

      <CommandDock
        presets={TASK_PRESETS}
        activeTaskKind={activeTaskKind}
        goalPrompt={goalPrompt}
        onGoalPromptChange={setGoalPrompt}
        onSelectTask={(taskKind) => void handleSelectTask(taskKind)}
        onSubmitGoalPrompt={() => void handleSubmitGoalPrompt()}
        controlMode={controlMode}
        onControlModeChange={setControlMode}
        arenaMode={arenaMode}
        isPolicyReady={isPolicyReady}
        isRunning={isRunning}
        isTraining={isTraining}
        isBusy={isBusy || (!engineConnected && !engineOffline)}
        busyLabel={!engineConnected && !engineOffline ? 'Connecting' : busyLabel}
        progress={progress}
        onRunToggle={() => void handleRunToggle()}
        onTrainAction={() => void handleTrainAction()}
        onStopTraining={() => void handleStopTraining()}
        onFixAndLearn={() => void handleFixAndLearn()}
        onResetScene={() => void handleResetScene()}
      />

      <JepaLabDrawer
        open={labOpen}
        onOpenChange={setLabOpen}
        backendLabel={backendLabel}
        mujocoVersion={mujocoVersion}
        torchVersion={torchVersion}
        regularizer={regularizer}
        onRegularizerChange={(mode) => void handleRegularizerChange(mode)}
        onFreshRetrain={() => void handleTrainAction()}
        isBusy={isBusy || !engineConnected}
        primarySummary={primarySummary}
        leftSummary={leftSummary}
        history={primaryHistory}
        compareHistory={vanillaHistory.length > 0 ? vanillaHistory : undefined}
        overheadRgbB64={overheadRgbB64}
        wristRgbB64={wristRgbB64}
        imaginedRgbB64={imaginedRgbB64}
        showGhostArm={showGhostArm}
        onShowGhostArmChange={setShowGhostArm}
        showEnergyFloor={showEnergyFloor}
        onShowEnergyFloorChange={setShowEnergyFloor}
      />

      <HardwareDialog
        open={dialogOpen}
        onOpenChange={setDialogOpen}
        activeTab={dialogTab}
        onTabChange={setDialogTab}
        serialSupported={serialSupported}
        hardwareConnected={hardwareConnected}
        hardwareStatus={hardwareStatus}
        streamToHardware={streamToHardware}
        onStreamToHardwareChange={setStreamToHardware}
        onConnectHardware={() => void handleConnectHardware()}
        onDisconnectHardware={() => void handleDisconnectHardware()}
        onEmergencyStop={() => void handleEmergencyStop()}
        currentJoints={primaryBench?.joints ?? getHomeJoints()}
        taskLabel={activeTaskLabel}
        modelSummary={primarySummary}
        regularizerLabel={regularizer.toUpperCase()}
        encoderRank={latestPrimaryMetrics ? latestPrimaryMetrics.encoderRank : null}
        onExportLeRobot={() => void handleExportLeRobot()}
        goalAgentSettings={goalAgentSettings}
        onSaveGoalAgentSettings={setGoalAgentSettings}
      />
    </main>
  );
}
