import {
  DemoEpisode,
  DualCameraObservation,
  EpisodeStep,
  Vec3,
} from '../lib/contracts';
import {
  GRIPPER_CLOSED,
  GRIPPER_OPEN,
  computeForwardKinematics,
  getHomeJoints,
  solveSO101IK,
} from './so101Kinematics';
import { RapierPhysicsWorld } from './physicsWorld';

export const CONTROL_DT = 1 / 20;

export interface ExpertEpisodeOptions {
  randomize?: boolean;
  jitterScale?: number;
  source?: 'auto' | 'human-correction' | 'self-play';
  preserveCurrentState?: boolean;
  applyDomainRandomization?: () => void;
}

interface Waypoint {
  joints: number[];
  maxSteps: number;
  minSteps?: number;
  settleTol?: number;
}

function runWaypoint(
  simWorld: RapierPhysicsWorld,
  captureObs: (targetWorld: RapierPhysicsWorld) => DualCameraObservation,
  wp: Waypoint,
  steps: EpisodeStep[]
): void {
  const minSteps = wp.minSteps ?? 2;
  const settleTol = wp.settleTol ?? 0.018;

  for (let s = 0; s < wp.maxSteps; s++) {
    const currentState = [...simWorld.joints];
    const obs = captureObs(simWorld);
    simWorld.setTargetJoints(wp.joints);
    simWorld.step(CONTROL_DT);
    const nextState = [...simWorld.joints];
    const action = [...nextState];
    action[5] = wp.joints[5];
    steps.push({
      obs,
      state: currentState,
      action,
    });

    const maxErr = wp.joints.reduce(
      (acc, targetVal, idx) => Math.max(acc, Math.abs(targetVal - nextState[idx])),
      0
    );
    if (maxErr < settleTol && s + 1 >= minSteps) {
      break;
    }
  }
}

function buildPickAndPlaceWaypoints(
  startPos: Vec3,
  destPos: Vec3,
  objSize: number,
  isStack: boolean,
  alreadyGrasped: boolean
): Waypoint[] {
  const hoverHeight = isStack ? 0.094 : 0.084;
  const graspY = Math.max(0.013, startPos.y + 0.001);
  const placeY = isStack ? destPos.y + 0.004 : objSize * 0.5 + 0.005;

  const liftUp: Waypoint = {
    joints: solveSO101IK(
      { x: startPos.x, y: hoverHeight, z: startPos.z },
      Math.PI,
      0,
      GRIPPER_CLOSED
    ),
    maxSteps: 7,
  };
  const moveOverDest: Waypoint = {
    joints: solveSO101IK(
      { x: destPos.x, y: hoverHeight, z: destPos.z },
      Math.PI,
      0,
      GRIPPER_CLOSED
    ),
    maxSteps: 9,
  };
  const descendDest: Waypoint = {
    joints: solveSO101IK(
      { x: destPos.x, y: placeY, z: destPos.z },
      Math.PI,
      0,
      GRIPPER_CLOSED
    ),
    maxSteps: 7,
    minSteps: 3,
    settleTol: 0.015,
  };
  const releaseDest: Waypoint = {
    joints: solveSO101IK(
      { x: destPos.x, y: placeY + 0.006, z: destPos.z },
      Math.PI,
      0,
      GRIPPER_OPEN
    ),
    maxSteps: 2,
    minSteps: 2,
  };
  const retreat: Waypoint = {
    joints: solveSO101IK(
      { x: destPos.x, y: hoverHeight, z: destPos.z },
      Math.PI,
      0,
      GRIPPER_OPEN
    ),
    maxSteps: 5,
  };

  if (alreadyGrasped) {
    return [liftUp, moveOverDest, descendDest, releaseDest, retreat];
  }

  const approachStart: Waypoint = {
    joints: solveSO101IK(
      { x: startPos.x, y: hoverHeight, z: startPos.z },
      Math.PI,
      0,
      GRIPPER_OPEN
    ),
    maxSteps: 7,
    minSteps: 3,
    settleTol: 0.015,
  };
  const descendStart: Waypoint = {
    joints: solveSO101IK(
      { x: startPos.x, y: graspY, z: startPos.z },
      Math.PI,
      0,
      GRIPPER_OPEN
    ),
    maxSteps: 7,
  };
  const closeGrasp: Waypoint = {
    joints: solveSO101IK(
      { x: startPos.x, y: graspY, z: startPos.z },
      Math.PI,
      0,
      GRIPPER_CLOSED
    ),
    maxSteps: 2,
    minSteps: 2,
  };

  return [
    approachStart,
    descendStart,
    closeGrasp,
    liftUp,
    moveOverDest,
    descendDest,
    releaseDest,
    retreat,
  ];
}

function computePushWristRoll(pos: Vec3, ux: number, uz: number, prevRoll?: number): number {
  const pan = Math.atan2(pos.x, Math.max(0.055, pos.z));
  let roll = pan + Math.atan2(ux, -uz);
  while (roll > Math.PI) roll -= Math.PI * 2;
  while (roll < -Math.PI) roll += Math.PI * 2;
  if (prevRoll !== undefined) {
    const alt1 = roll + Math.PI;
    const alt2 = roll - Math.PI;
    const candidates = [roll, alt1, alt2].filter((r) => r >= -2.65 && r <= 2.75);
    let best = candidates[0] ?? roll;
    let bestDiff = Math.abs(best - prevRoll);
    for (const c of candidates) {
      const diff = Math.abs(c - prevRoll);
      if (diff < bestDiff) {
        best = c;
        bestDiff = diff;
      }
    }
    return best;
  }
  if (roll > Math.PI * 0.75) roll -= Math.PI;
  if (roll < -Math.PI * 0.75) roll += Math.PI;
  return roll;
}

function executePushEpisode(
  simWorld: RapierPhysicsWorld,
  captureObs: (targetWorld: RapierPhysicsWorld) => DualCameraObservation,
  steps: EpisodeStep[]
): void {
  const getTargetPos = (): Vec3 | null => {
    const obj = simWorld.getObjectStates().find((o) => o.id === simWorld.spec.targetObjectId);
    return obj ? obj.position : null;
  };

  const initialPos = getTargetPos();
  if (!initialPos) {
    return;
  }
  const destPos = simWorld.getDestinationPoint();
  const dx0 = destPos.x - initialPos.x;
  const dz0 = destPos.z - initialPos.z;
  const dist0 = Math.max(0.001, Math.hypot(dx0, dz0));
  const ux0 = dx0 / dist0;
  const uz0 = dz0 / dist0;
  const pushGrip = 0.2;
  const cradleOffset = 0.021;

  const behind: Vec3 = {
    x: Math.max(-0.155, Math.min(0.155, initialPos.x - ux0 * 0.036)),
    y: 0.014,
    z: Math.max(0.085, Math.min(0.24, initialPos.z - uz0 * 0.036)),
  };
  let curRoll = computePushWristRoll(behind, ux0, uz0);

  runWaypoint(
    simWorld,
    captureObs,
    {
      joints: solveSO101IK({ x: behind.x, y: 0.072, z: behind.z }, Math.PI, curRoll, pushGrip),
      maxSteps: 7,
    },
    steps
  );
  runWaypoint(
    simWorld,
    captureObs,
    {
      joints: solveSO101IK(behind, Math.PI, curRoll, pushGrip),
      maxSteps: 5,
    },
    steps
  );

  for (let seg = 0; seg < 16; seg++) {
    const curPos = getTargetPos() ?? initialPos;
    const dx = destPos.x - curPos.x;
    const dz = destPos.z - curPos.z;
    const rem = Math.hypot(dx, dz);
    const alongGoal = (curPos.x - initialPos.x) * ux0 + (curPos.z - initialPos.z) * uz0;
    if (rem < 0.026 || alongGoal >= dist0 - 0.014) {
      break;
    }
    const ux = dx / rem;
    const uz = dz / rem;
    const curTip = computeForwardKinematics(simWorld.joints).tip;
    const desiredPuckAdvance = Math.min(rem, 0.02);
    const goalTipX = curPos.x + ux * (desiredPuckAdvance - cradleOffset);
    const goalTipZ = curPos.z + uz * (desiredPuckAdvance - cradleOffset);
    const moveDx = goalTipX - curTip.x;
    const moveDz = goalTipZ - curTip.z;
    const moveDist = Math.hypot(moveDx, moveDz);
    const maxStep = 0.018;
    const scale = moveDist > maxStep ? maxStep / moveDist : 1;

    const tipTarget: Vec3 = {
      x: Math.max(-0.15, Math.min(0.15, curTip.x + moveDx * scale)),
      y: 0.014,
      z: Math.max(0.09, Math.min(0.235, curTip.z + moveDz * scale)),
    };
    curRoll = computePushWristRoll(tipTarget, ux, uz, curRoll);
    runWaypoint(
      simWorld,
      captureObs,
      {
        joints: solveSO101IK(tipTarget, Math.PI, curRoll, pushGrip),
        maxSteps: 3,
        minSteps: 2,
      },
      steps
    );
  }

  const finalTip = computeForwardKinematics(simWorld.joints).tip;
  runWaypoint(
    simWorld,
    captureObs,
    {
      joints: solveSO101IK(
        { x: finalTip.x, y: 0.084, z: finalTip.z },
        Math.PI,
        curRoll,
        GRIPPER_OPEN
      ),
      maxSteps: 5,
    },
    steps
  );
}

export function generateExpertEpisode(
  world: RapierPhysicsWorld,
  captureObs: (targetWorld: RapierPhysicsWorld) => DualCameraObservation,
  options?: ExpertEpisodeOptions
): DemoEpisode {
  const randomize = options?.randomize ?? true;
  const jitterScale = options?.jitterScale ?? 1;
  const source = options?.source ?? 'auto';

  options?.applyDomainRandomization?.();

  const simWorld = options?.preserveCurrentState
    ? world.cloneState()
    : new RapierPhysicsWorld(world.spec);

  try {
    if (!options?.preserveCurrentState) {
      simWorld.reset(randomize, jitterScale);
    }

    const goalPreview = simWorld.createGoalPreviewWorld();
    let goalObs: DualCameraObservation;
    try {
      goalObs = captureObs(goalPreview);
    } finally {
      goalPreview.dispose();
    }
    const goalState = getHomeJoints();

    const steps: EpisodeStep[] = [];

    if (simWorld.spec.taskKind === 'push') {
      executePushEpisode(simWorld, captureObs, steps);
    } else {
      const targetObj = simWorld
        .getObjectStates()
        .find((o) => o.id === simWorld.spec.targetObjectId);
      const destPos = simWorld.getDestinationPoint();
      if (targetObj) {
        const waypoints = buildPickAndPlaceWaypoints(
          targetObj.position,
          destPos,
          targetObj.size,
          simWorld.spec.taskKind === 'stack',
          targetObj.grasped
        );
        for (const wp of waypoints) {
          runWaypoint(simWorld, captureObs, wp, steps);
        }
      }
    }

    const { success } = simWorld.evaluateGoal();

    return {
      id: `ep_${Date.now()}_${Math.floor(Math.random() * 100000)}`,
      taskName: simWorld.spec.name,
      goalText: simWorld.spec.goalText,
      source,
      rating: source === 'human-correction' ? 'good' : success ? 'good' : 'unrated',
      success,
      steps,
      goalObs,
      goalState,
      createdAt: Date.now(),
    };
  } finally {
    simWorld.dispose();
  }
}

export function generateRecoveryEpisode(
  world: RapierPhysicsWorld,
  captureObs: (targetWorld: RapierPhysicsWorld) => DualCameraObservation
): DemoEpisode {
  return generateExpertEpisode(world, captureObs, {
    randomize: false,
    source: 'human-correction',
    preserveCurrentState: true,
  });
}

export function generateDemoDataset(
  world: RapierPhysicsWorld,
  captureObs: (targetWorld: RapierPhysicsWorld) => DualCameraObservation,
  count: number,
  options?: {
    randomize?: boolean;
    applyDomainRandomization?: () => void;
    onProgress?: (done: number, total: number) => void;
  }
): DemoEpisode[] {
  const episodes: DemoEpisode[] = [];
  for (let i = 0; i < count; i++) {
    let episode = generateExpertEpisode(world, captureObs, {
      randomize: options?.randomize ?? true,
      jitterScale: i === 0 ? 0.35 : 1.0,
      source: 'auto',
      applyDomainRandomization: options?.applyDomainRandomization,
    });
    if (!episode.success) {
      const retry = generateExpertEpisode(world, captureObs, {
        randomize: options?.randomize ?? true,
        jitterScale: 0.75,
        source: 'auto',
        applyDomainRandomization: options?.applyDomainRandomization,
      });
      if (retry.success) {
        episode = retry;
      }
    }
    episodes.push(episode);
    options?.onProgress?.(i + 1, count);
  }
  return episodes;
}
