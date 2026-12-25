import { JOINT_COUNT, Quat, Vec3 } from '../lib/contracts';

export { JOINT_COUNT };

export interface JointSpec {
  name: string;
  min: number;
  max: number;
  home: number;
}

export interface ForwardKinematicsResult {
  base: Vec3;
  shoulder: Vec3;
  elbow: Vec3;
  wrist: Vec3;
  palmAnchor: Vec3;
  palmCenter: Vec3;
  tip: Vec3;
  leftJaw: Vec3;
  rightJaw: Vec3;
  jawHalfGap: number;
  wristQuat: Quat;
  tipAxis: Vec3;
  lateralAxis: Vec3;
  pitch: number;
  yaw: number;
}

export const SO101_GEOMETRY = {
  baseHeight: 0.062,
  upperArmLength: 0.1159,
  forearmLength: 0.135,
  gripperLength: 0.092,
  palmOffset: 0.024,
  jawLength: 0.06,
  jawThickness: 0.007,
  jawDepth: 0.015,
  jawCenterLocalY: 0.048,
  jawMinHalfGap: 0.0105,
  jawOpenExtraHalfGap: 0.024,
} as const;

export const SO101_JOINTS: readonly JointSpec[] = [
  { name: 'shoulder_pan', min: -1.91986, max: 1.91986, home: 0.0 },
  { name: 'shoulder_lift', min: -1.74533, max: 1.74533, home: 0.06 },
  { name: 'elbow_flex', min: -1.69, max: 1.69, home: 1.32 },
  { name: 'wrist_flex', min: -1.65806, max: 1.65806, home: 1.62 },
  { name: 'wrist_roll', min: -2.74385, max: 2.84121, home: 0.0 },
  { name: 'gripper', min: -0.17453, max: 1.74533, home: 0.95 },
];

export const GRIPPER_OPEN = 1.05;
export const GRIPPER_CLOSED = 0.08;

export function getHomeJoints(): number[] {
  return SO101_JOINTS.map((spec) => spec.home);
}

export function clampJoint(index: number, value: number): number {
  const spec = SO101_JOINTS[index];
  if (!Number.isFinite(value)) {
    return spec.home;
  }
  return Math.max(spec.min, Math.min(spec.max, value));
}

export function clampJoints(joints: number[]): number[] {
  const out = new Array<number>(JOINT_COUNT);
  for (let i = 0; i < JOINT_COUNT; i++) {
    out[i] = clampJoint(i, joints[i] ?? SO101_JOINTS[i].home);
  }
  return out;
}

export function normalizeJoints(joints: number[]): number[] {
  return SO101_JOINTS.map((spec, index) => {
    const val = clampJoint(index, joints[index] ?? spec.home);
    const span = spec.max - spec.min;
    return ((val - spec.min) / span) * 2 - 1;
  });
}

export function denormalizeJoints(normalized: number[]): number[] {
  return SO101_JOINTS.map((spec, index) => {
    const raw = normalized[index] ?? 0;
    const clipped = Math.max(-1, Math.min(1, Number.isFinite(raw) ? raw : 0));
    return spec.min + (clipped + 1) * 0.5 * (spec.max - spec.min);
  });
}

export function computeJawHalfGap(gripper: number): number {
  const openFrac = Math.max(
    0,
    Math.min(1.25, (gripper - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED))
  );
  return SO101_GEOMETRY.jawMinHalfGap + openFrac * SO101_GEOMETRY.jawOpenExtraHalfGap;
}

export function multiplyQuat(a: Quat, b: Quat): Quat {
  return {
    x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  };
}

export function conjugateQuat(q: Quat): Quat {
  return { x: -q.x, y: -q.y, z: -q.z, w: q.w };
}

export function normalizeQuat(q: Quat): Quat {
  const mag = Math.hypot(q.x, q.y, q.z, q.w);
  if (mag < 1e-9) {
    return { x: 0, y: 0, z: 0, w: 1 };
  }
  return { x: q.x / mag, y: q.y / mag, z: q.z / mag, w: q.w / mag };
}

export function quatFromAxisAngle(axis: Vec3, angle: number): Quat {
  const half = angle * 0.5;
  const s = Math.sin(half);
  const mag = Math.hypot(axis.x, axis.y, axis.z) || 1;
  return {
    x: (axis.x / mag) * s,
    y: (axis.y / mag) * s,
    z: (axis.z / mag) * s,
    w: Math.cos(half),
  };
}

export function quatFromYaw(yaw: number): Quat {
  return { x: 0, y: Math.sin(yaw * 0.5), z: 0, w: Math.cos(yaw * 0.5) };
}

export function rotateVecByQuat(q: Quat, v: Vec3): Vec3 {
  const tx = 2 * (q.y * v.z - q.z * v.y);
  const ty = 2 * (q.z * v.x - q.x * v.z);
  const tz = 2 * (q.x * v.y - q.y * v.x);
  return {
    x: v.x + q.w * tx + (q.y * tz - q.z * ty),
    y: v.y + q.w * ty + (q.z * tx - q.x * tz),
    z: v.z + q.w * tz + (q.x * ty - q.y * tx),
  };
}

export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
}

export function subVec3(a: Vec3, b: Vec3): Vec3 {
  return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
}

export function computeForwardKinematics(
  joints: number[],
  overrideJawHalfGap?: number
): ForwardKinematicsResult {
  const safe = clampJoints(joints);
  const [pan, lift, elbow, wrist, roll, gripper] = safe;
  const {
    baseHeight,
    upperArmLength,
    forearmLength,
    gripperLength,
    palmOffset,
    jawCenterLocalY,
  } = SO101_GEOMETRY;

  const sinPan = Math.sin(pan);
  const cosPan = Math.cos(pan);

  const rElbow = upperArmLength * Math.sin(lift);
  const yElbow = baseHeight + upperArmLength * Math.cos(lift);

  const phi2 = lift + elbow;
  const rWrist = rElbow + forearmLength * Math.sin(phi2);
  const yWrist = yElbow + forearmLength * Math.cos(phi2);

  const phi3 = phi2 + wrist;
  const rPalmAnchor = rWrist + palmOffset * Math.sin(phi3);
  const yPalmAnchor = yWrist + palmOffset * Math.cos(phi3);

  const rTip = rWrist + gripperLength * Math.sin(phi3);
  const yTip = yWrist + gripperLength * Math.cos(phi3);

  const qPan = quatFromAxisAngle({ x: 0, y: 1, z: 0 }, pan);
  const qPitch = quatFromAxisAngle({ x: 1, y: 0, z: 0 }, phi3);
  const qRoll = quatFromAxisAngle({ x: 0, y: 1, z: 0 }, roll);
  const wristQuat = normalizeQuat(multiplyQuat(multiplyQuat(qPan, qPitch), qRoll));

  const palmAnchor: Vec3 = {
    x: rPalmAnchor * sinPan,
    y: yPalmAnchor,
    z: rPalmAnchor * cosPan,
  };

  const jawHalfGap = overrideJawHalfGap ?? computeJawHalfGap(gripper);
  const palmCenter = addVec3(palmAnchor, rotateVecByQuat(wristQuat, { x: 0, y: 0.009, z: 0 }));
  const leftJaw = addVec3(
    palmAnchor,
    rotateVecByQuat(wristQuat, { x: -jawHalfGap, y: jawCenterLocalY, z: 0 })
  );
  const rightJaw = addVec3(
    palmAnchor,
    rotateVecByQuat(wristQuat, { x: jawHalfGap, y: jawCenterLocalY, z: 0 })
  );

  const tipAxis = rotateVecByQuat(wristQuat, { x: 0, y: 1, z: 0 });
  const lateralAxis = rotateVecByQuat(wristQuat, { x: 1, y: 0, z: 0 });

  return {
    base: { x: 0, y: 0, z: 0 },
    shoulder: { x: 0, y: baseHeight, z: 0 },
    elbow: { x: rElbow * sinPan, y: yElbow, z: rElbow * cosPan },
    wrist: { x: rWrist * sinPan, y: yWrist, z: rWrist * cosPan },
    palmAnchor,
    palmCenter,
    tip: { x: rTip * sinPan, y: yTip, z: rTip * cosPan },
    leftJaw,
    rightJaw,
    jawHalfGap,
    wristQuat,
    tipAxis,
    lateralAxis,
    pitch: phi3,
    yaw: pan,
  };
}

function solvePlanarIK(
  rTip: number,
  yTip: number,
  pitch: number
): { lift: number; elbow: number; wrist: number; rawWrist: number } {
  const { baseHeight, upperArmLength, forearmLength, gripperLength } = SO101_GEOMETRY;

  const rWrist = Math.max(0.025, rTip - gripperLength * Math.sin(pitch));
  const yWrist = yTip - gripperLength * Math.cos(pitch);

  const dr = rWrist;
  const dy = yWrist - baseHeight;

  const minReach = Math.abs(forearmLength - upperArmLength) + 0.01;
  const maxReach = upperArmLength + forearmLength - 0.004;
  const rawDist = Math.hypot(dr, dy);
  const dist = Math.max(minReach, Math.min(maxReach, rawDist));

  const scale = rawDist > 1e-6 ? dist / rawDist : 1;
  const cDr = dr * scale;
  const cDy = dy * scale;

  const cosElbow = Math.max(
    -1,
    Math.min(
      1,
      (dist * dist - upperArmLength * upperArmLength - forearmLength * forearmLength) /
        (2 * upperArmLength * forearmLength)
    )
  );

  const elbow = clampJoint(2, Math.acos(cosElbow));
  const targetAngle = Math.atan2(cDr, cDy);
  const beta = Math.atan2(
    forearmLength * Math.sin(elbow),
    upperArmLength + forearmLength * Math.cos(elbow)
  );
  const lift = clampJoint(1, targetAngle - beta);
  const rawWrist = pitch - (lift + elbow);
  const wrist = clampJoint(3, rawWrist);

  return { lift, elbow, wrist, rawWrist };
}

export function solveSO101IK(
  target: Vec3,
  desiredPitch = Math.PI,
  wristRoll = 0,
  gripper = GRIPPER_OPEN
): number[] {
  const safeZ = Math.max(0.055, target.z);
  const pan = clampJoint(0, Math.atan2(target.x, safeZ));
  const rTip = Math.hypot(target.x, safeZ);

  let sol = solvePlanarIK(rTip, target.y, desiredPitch);
  if (Math.abs(sol.rawWrist - sol.wrist) > 0.005) {
    const feasiblePitch = sol.lift + sol.elbow + sol.wrist;
    sol = solvePlanarIK(rTip, target.y, feasiblePitch);
  }

  return [
    pan,
    sol.lift,
    sol.elbow,
    sol.wrist,
    clampJoint(4, wristRoll),
    clampJoint(5, gripper),
  ];
}

export function lerpJoints(from: number[], to: number[], alpha: number): number[] {
  const t = Math.max(0, Math.min(1, alpha));
  return from.map((val, i) => val + (to[i] - val) * t);
}

export function distanceVec3(a: Vec3, b: Vec3): number {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}
