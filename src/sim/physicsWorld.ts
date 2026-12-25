import RAPIER from '@dimforge/rapier3d-compat';
import {
  GoalZone,
  ObjectShape,
  Quat,
  SceneObjectState,
  SceneSpec,
  Vec3,
  WorldTelemetry,
} from '../lib/contracts';
import {
  GRIPPER_CLOSED,
  GRIPPER_OPEN,
  SO101_GEOMETRY,
  clampJoints,
  computeForwardKinematics,
  computeJawHalfGap,
  conjugateQuat,
  getHomeJoints,
  multiplyQuat,
  normalizeQuat,
  quatFromYaw,
  rotateVecByQuat,
  subVec3,
} from './so101Kinematics';

export const SCENE_PRESETS: SceneSpec[] = [
  {
    id: 'pick_place',
    name: 'Pick & Place',
    subtitle: 'Red cube to green pad',
    goalText: 'Pick the red cube and place it on the green target pad',
    taskKind: 'pick_place',
    targetObjectId: 'red_cube',
    destinationZoneId: 'green_pad',
    objects: [
      {
        id: 'red_cube',
        label: 'Red Cube',
        shape: 'cube',
        color: '#ef4444',
        size: 0.028,
        spawnCenter: { x: -0.072, y: 0.014, z: 0.165 },
        spawnJitterX: 0.042,
        spawnJitterZ: 0.026,
      },
    ],
    zones: [
      {
        id: 'green_pad',
        label: 'Green Pad',
        color: '#10b981',
        position: { x: 0.072, y: 0.001, z: 0.165 },
        radius: 0.044,
      },
    ],
  },
  {
    id: 'precision_stack',
    name: 'Precision Stack',
    subtitle: 'Orange block on blue base',
    goalText: 'Pick the orange cube and stack it cleanly onto the blue cube',
    taskKind: 'stack',
    targetObjectId: 'orange_cube',
    destinationObjectId: 'blue_base',
    objects: [
      {
        id: 'orange_cube',
        label: 'Orange Cube',
        shape: 'cube',
        color: '#f97316',
        size: 0.026,
        spawnCenter: { x: -0.068, y: 0.013, z: 0.168 },
        spawnJitterX: 0.02,
        spawnJitterZ: 0.016,
      },
      {
        id: 'blue_base',
        label: 'Blue Base',
        shape: 'cube',
        color: '#3b82f6',
        size: 0.03,
        spawnCenter: { x: 0.064, y: 0.015, z: 0.165 },
        spawnJitterX: 0.01,
        spawnJitterZ: 0.01,
      },
    ],
    zones: [],
  },
  {
    id: 'contact_push',
    name: 'Contact Push',
    subtitle: 'Slide cyan puck into amber zone',
    goalText: 'Push the cyan puck across the table into the amber goal zone',
    taskKind: 'push',
    targetObjectId: 'cyan_puck',
    destinationZoneId: 'amber_zone',
    objects: [
      {
        id: 'cyan_puck',
        label: 'Cyan Puck',
        shape: 'cylinder',
        color: '#06b6d4',
        size: 0.032,
        spawnCenter: { x: -0.058, y: 0.0115, z: 0.168 },
        spawnJitterX: 0.018,
        spawnJitterZ: 0.016,
      },
    ],
    zones: [
      {
        id: 'amber_zone',
        label: 'Amber Zone',
        color: '#f59e0b',
        position: { x: 0.066, y: 0.001, z: 0.168 },
        radius: 0.042,
      },
    ],
  },
];

interface ManagedObject {
  id: string;
  label: string;
  shape: ObjectShape;
  color: string;
  size: number;
  halfHeight: number;
  body: RAPIER.RigidBody;
  collider: RAPIER.Collider;
  grasped: boolean;
}

let rapierInitPromise: Promise<void> | null = null;
let rapierInitialized = false;

export async function initPhysicsEngine(): Promise<void> {
  if (rapierInitialized) {
    return;
  }
  if (!rapierInitPromise) {
    rapierInitPromise = RAPIER.init().then(() => {
      rapierInitialized = true;
    });
  }
  await rapierInitPromise;
}

export function isPhysicsEngineReady(): boolean {
  return rapierInitialized;
}

export function getObjectHalfHeight(shape: ObjectShape, size: number): number {
  return shape === 'cylinder' ? size * 0.36 : size * 0.5;
}

export class RapierPhysicsWorld {
  spec: SceneSpec;
  joints: number[];
  targetJoints: number[];
  zones: GoalZone[] = [];
  stepCount = 0;

  private world: RAPIER.World;
  private objects = new Map<string, ManagedObject>();
  private objectOrder: string[] = [];
  private palmBody!: RAPIER.RigidBody;
  private leftJawBody!: RAPIER.RigidBody;
  private rightJawBody!: RAPIER.RigidBody;
  private graspedObjectId: string | null = null;
  private effectiveJawHalfGap: number;

  private userGrabbedId: string | null = null;
  private userGrabTarget: Vec3 = { x: 0, y: 0.04, z: 0.165 };
  private disposed = false;

  static async create(spec: SceneSpec): Promise<RapierPhysicsWorld> {
    await initPhysicsEngine();
    return new RapierPhysicsWorld(spec);
  }

  constructor(spec: SceneSpec) {
    if (!rapierInitialized) {
      throw new Error('Rapier3D WASM not initialized. Call await initPhysicsEngine() first.');
    }
    this.spec = spec;
    this.joints = getHomeJoints();
    this.targetJoints = getHomeJoints();
    this.effectiveJawHalfGap = computeJawHalfGap(this.joints[5]);
    this.world = new RAPIER.World({ x: 0, y: -9.81, z: 0 });
    this.world.timestep = 1 / 120;
    this.buildEnvironmentAndGripper();
    this.reset(false);
  }

  private buildEnvironmentAndGripper(): void {
    const tableBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.fixed().setTranslation(0, -0.02, 0.12)
    );
    const tableCollider = RAPIER.ColliderDesc.cuboid(0.32, 0.02, 0.26)
      .setFriction(0.84)
      .setRestitution(0.06);
    this.world.createCollider(tableCollider, tableBody);

    const wallSpecs: Array<[number, number, number, number, number, number]> = [
      [-0.215, 0.06, 0.145, 0.006, 0.08, 0.14],
      [0.215, 0.06, 0.145, 0.006, 0.08, 0.14],
      [0, 0.06, 0.025, 0.22, 0.08, 0.006],
      [0, 0.06, 0.275, 0.22, 0.08, 0.006],
    ];
    for (const [wx, wy, wz, hx, hy, hz] of wallSpecs) {
      const wallBody = this.world.createRigidBody(
        RAPIER.RigidBodyDesc.fixed().setTranslation(wx, wy, wz)
      );
      this.world.createCollider(
        RAPIER.ColliderDesc.cuboid(hx, hy, hz).setFriction(0.4).setRestitution(0.25),
        wallBody
      );
    }

    const fk = computeForwardKinematics(this.joints);
    this.palmBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.kinematicPositionBased()
        .setTranslation(fk.palmCenter.x, fk.palmCenter.y, fk.palmCenter.z)
        .setRotation(fk.wristQuat)
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cuboid(0.021, 0.0085, 0.011).setFriction(0.6).setRestitution(0.05),
      this.palmBody
    );

    const jawHalfThickness = SO101_GEOMETRY.jawThickness * 0.42;
    const jawHalfLength = SO101_GEOMETRY.jawLength * 0.5;
    const jawHalfDepth = SO101_GEOMETRY.jawDepth * 0.41;

    this.leftJawBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.kinematicPositionBased()
        .setTranslation(fk.leftJaw.x, fk.leftJaw.y, fk.leftJaw.z)
        .setRotation(fk.wristQuat)
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cuboid(jawHalfThickness, jawHalfLength, jawHalfDepth)
        .setFriction(1.25)
        .setRestitution(0.01),
      this.leftJawBody
    );

    this.rightJawBody = this.world.createRigidBody(
      RAPIER.RigidBodyDesc.kinematicPositionBased()
        .setTranslation(fk.rightJaw.x, fk.rightJaw.y, fk.rightJaw.z)
        .setRotation(fk.wristQuat)
    );
    this.world.createCollider(
      RAPIER.ColliderDesc.cuboid(jawHalfThickness, jawHalfLength, jawHalfDepth)
        .setFriction(1.25)
        .setRestitution(0.01),
      this.rightJawBody
    );
  }

  private clearDynamicObjects(): void {
    for (const item of this.objects.values()) {
      this.world.removeRigidBody(item.body);
    }
    this.objects.clear();
    this.objectOrder = [];
    this.graspedObjectId = null;
    this.userGrabbedId = null;
  }

  private spawnObject(
    specObj: SceneSpec['objects'][number],
    position: Vec3,
    quaternion: Quat,
    velocity: Vec3
  ): void {
    const halfHeight = getObjectHalfHeight(specObj.shape, specObj.size);
    const isCube = specObj.shape === 'cube';
    const bodyDesc = RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(position.x, position.y, position.z)
      .setRotation(quaternion)
      .setLinvel(velocity.x, velocity.y, velocity.z)
      .setLinearDamping(isCube ? 1.6 : 0.32)
      .setAngularDamping(isCube ? 2.0 : 0.7)
      .setCcdEnabled(true);

    const body = this.world.createRigidBody(bodyDesc);
    const colliderDesc =
      specObj.shape === 'cylinder'
        ? RAPIER.ColliderDesc.cylinder(halfHeight, specObj.size * 0.54)
        : RAPIER.ColliderDesc.cuboid(specObj.size * 0.5, halfHeight, specObj.size * 0.5);

    colliderDesc
      .setDensity(1200)
      .setFriction(isCube ? 1.15 : 0.55)
      .setRestitution(isCube ? 0.02 : 0.1);

    const collider = this.world.createCollider(colliderDesc, body);
    this.objects.set(specObj.id, {
      id: specObj.id,
      label: specObj.label,
      shape: specObj.shape,
      color: specObj.color,
      size: specObj.size,
      halfHeight,
      body,
      collider,
      grasped: false,
    });
    this.objectOrder.push(specObj.id);
  }

  setScene(spec: SceneSpec, randomize = false): void {
    this.spec = spec;
    this.reset(randomize);
  }

  reset(randomize = true, jitterScale = 1): void {
    this.clearDynamicObjects();
    this.joints = getHomeJoints();
    this.targetJoints = getHomeJoints();
    this.stepCount = 0;
    this.effectiveJawHalfGap = computeJawHalfGap(this.joints[5]);

    this.zones = this.spec.zones.map((z) => ({
      ...z,
      position: { ...z.position },
    }));

    for (const o of this.spec.objects) {
      const jx = randomize ? (Math.random() * 2 - 1) * o.spawnJitterX * jitterScale : 0;
      const jz = randomize ? (Math.random() * 2 - 1) * o.spawnJitterZ * jitterScale : 0;
      const halfH = getObjectHalfHeight(o.shape, o.size);
      const pos: Vec3 = {
        x: Math.max(-0.125, Math.min(0.125, o.spawnCenter.x + jx)),
        y: halfH + 0.0005,
        z: Math.max(0.125, Math.min(0.22, o.spawnCenter.z + jz)),
      };
      const yaw = randomize ? (Math.random() - 0.5) * 0.35 : 0;
      this.spawnObject(o, pos, quatFromYaw(yaw), { x: 0, y: 0, z: 0 });
    }

    this.teleportKinematicGripper();
    this.world.timestep = 1 / 120;
    for (let i = 0; i < 4; i++) {
      this.world.step();
    }
  }

  private teleportKinematicGripper(): void {
    const fk = computeForwardKinematics(this.joints, this.effectiveJawHalfGap);
    this.palmBody.setTranslation(fk.palmCenter, true);
    this.palmBody.setRotation(fk.wristQuat, true);
    this.leftJawBody.setTranslation(fk.leftJaw, true);
    this.leftJawBody.setRotation(fk.wristQuat, true);
    this.rightJawBody.setTranslation(fk.rightJaw, true);
    this.rightJawBody.setRotation(fk.wristQuat, true);
  }

  setTargetJoints(nextTarget: number[]): void {
    this.targetJoints = clampJoints(nextTarget);
  }

  setJointsImmediate(nextJoints: number[]): void {
    this.joints = clampJoints(nextJoints);
    this.targetJoints = [...this.joints];
    this.effectiveJawHalfGap = computeJawHalfGap(this.joints[5]);
    this.teleportKinematicGripper();
  }

  setGoalPosition(pos: Vec3): void {
    const cx = Math.max(-0.125, Math.min(0.125, pos.x));
    const cz = Math.max(0.12, Math.min(0.225, pos.z));
    if (this.zones.length > 0) {
      this.zones[0].position = { x: cx, y: 0.001, z: cz };
    } else if (this.spec.destinationObjectId) {
      const destObj = this.objects.get(this.spec.destinationObjectId);
      if (destObj) {
        destObj.grasped = false;
        if (this.graspedObjectId === destObj.id) {
          this.graspedObjectId = null;
        }
        destObj.body.setTranslation({ x: cx, y: destObj.halfHeight + 0.001, z: cz }, true);
        destObj.body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
        destObj.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
        destObj.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
      }
    }
  }

  disturbTargetObject(): void {
    const item = this.objects.get(this.spec.targetObjectId);
    if (!item) {
      return;
    }
    item.grasped = false;
    if (this.graspedObjectId === item.id) {
      this.graspedObjectId = null;
    }
    const p = item.body.translation();
    const nx = Math.max(-0.115, Math.min(0.115, p.x + (Math.random() > 0.5 ? 0.048 : -0.048)));
    const nz = Math.max(0.132, Math.min(0.212, p.z + (Math.random() - 0.5) * 0.036));
    item.body.setTranslation({ x: nx, y: item.halfHeight + 0.012, z: nz }, true);
    item.body.setLinvel({ x: (Math.random() - 0.5) * 0.14, y: 0.08, z: (Math.random() - 0.5) * 0.14 }, true);
    item.body.setAngvel({ x: (Math.random() - 0.5) * 3, y: (Math.random() - 0.5) * 4, z: (Math.random() - 0.5) * 3 }, true);
  }

  startGrabObject(id: string): boolean {
    const item = this.objects.get(id);
    if (!item) {
      return false;
    }
    if (this.graspedObjectId === id) {
      this.graspedObjectId = null;
      item.grasped = false;
    }
    this.userGrabbedId = id;
    const p = item.body.translation();
    this.userGrabTarget = {
      x: p.x,
      y: Math.max(item.halfHeight + 0.018, p.y),
      z: p.z,
    };
    item.body.wakeUp();
    return true;
  }

  moveGrabbedObject(worldPos: Vec3): void {
    if (!this.userGrabbedId) {
      return;
    }
    const item = this.objects.get(this.userGrabbedId);
    if (!item) {
      return;
    }
    this.userGrabTarget = {
      x: Math.max(-0.185, Math.min(0.185, worldPos.x)),
      y: Math.max(item.halfHeight + 0.016, Math.min(0.16, worldPos.y)),
      z: Math.max(0.06, Math.min(0.25, worldPos.z)),
    };
  }

  releaseGrabbedObject(throwVel?: Vec3): void {
    if (!this.userGrabbedId) {
      return;
    }
    const item = this.objects.get(this.userGrabbedId);
    this.userGrabbedId = null;
    if (!item) {
      return;
    }
    if (throwVel) {
      const speed = Math.hypot(throwVel.x, throwVel.y, throwVel.z);
      const maxSpeed = 1.65;
      const scale = speed > maxSpeed ? maxSpeed / speed : 1;
      item.body.setLinvel(
        {
          x: throwVel.x * scale,
          y: Math.max(-0.4, Math.min(0.95, throwVel.y * scale)),
          z: throwVel.z * scale,
        },
        true
      );
      item.body.setAngvel(
        {
          x: throwVel.z * scale * 5.5,
          y: (throwVel.x - throwVel.z) * scale * 2.5,
          z: -throwVel.x * scale * 5.5,
        },
        true
      );
    }
  }

  getGrabbedUserObjectId(): string | null {
    return this.userGrabbedId;
  }

  getEffectiveJawOffset(): number {
    return this.effectiveJawHalfGap;
  }

  getDestinationPoint(): Vec3 {
    if (this.spec.destinationZoneId) {
      const zone = this.zones.find((z) => z.id === this.spec.destinationZoneId);
      if (zone) {
        const target = this.objects.get(this.spec.targetObjectId);
        return {
          x: zone.position.x,
          y: target ? target.halfHeight : 0.014,
          z: zone.position.z,
        };
      }
    }
    if (this.spec.destinationObjectId) {
      const destObj = this.objects.get(this.spec.destinationObjectId);
      const targetObj = this.objects.get(this.spec.targetObjectId);
      if (destObj && targetObj) {
        const dp = destObj.body.translation();
        return {
          x: dp.x,
          y: dp.y + destObj.halfHeight + targetObj.halfHeight,
          z: dp.z,
        };
      }
    }
    return { x: 0.072, y: 0.014, z: 0.165 };
  }

  private findGraspableObjectInCavity(
    fk: ReturnType<typeof computeForwardKinematics>
  ): ManagedObject | null {
    if (this.spec.taskKind === 'push') {
      return null;
    }
    const invQ = conjugateQuat(fk.wristQuat);
    let best: ManagedObject | null = null;
    let bestScore = Infinity;

    for (const id of this.objectOrder) {
      if (id === this.userGrabbedId) {
        continue;
      }
      const item = this.objects.get(id);
      if (!item) {
        continue;
      }
      const p = item.body.translation();
      const local = rotateVecByQuat(invQ, subVec3(p, fk.palmAnchor));
      const alongCenter = SO101_GEOMETRY.gripperLength - SO101_GEOMETRY.palmOffset;
      const dx = Math.abs(local.x);
      const dy = Math.abs(local.y - alongCenter);
      const dz = Math.abs(local.z);
      const maxX = item.size * 0.5 + fk.jawHalfGap + 0.004;
      const maxY = item.size * 0.8 + 0.022;
      const maxZ = item.size * 0.78 + 0.018;
      if (dx < maxX && dy < maxY && dz < maxZ) {
        const score = Math.hypot(dx, dy, dz);
        if (score < bestScore) {
          bestScore = score;
          best = item;
        }
      }
    }
    return best;
  }

  private applyCompliantGrasp(
    item: ManagedObject,
    fk: ReturnType<typeof computeForwardKinematics>,
    tipVel: Vec3,
    subDt: number
  ): void {
    const p = item.body.translation();
    const v = item.body.linvel();
    const targetPos: Vec3 = {
      x: fk.tip.x,
      y: Math.max(item.halfHeight + 0.0005, fk.tip.y),
      z: fk.tip.z,
    };

    const errX = targetPos.x - p.x;
    const errY = targetPos.y - p.y;
    const errZ = targetPos.z - p.z;
    const dist = Math.hypot(errX, errY, errZ);

    if (dist > 0.056) {
      item.grasped = false;
      this.graspedObjectId = null;
      return;
    }

    const kp = 520;
    const kd = 38;
    let ax = kp * errX + kd * (tipVel.x - v.x);
    let ay = kp * errY + kd * (tipVel.y - v.y) + 9.81;
    let az = kp * errZ + kd * (tipVel.z - v.z);

    const maxAccel = 72;
    const mag = Math.hypot(ax, ay, az);
    if (mag > maxAccel) {
      const s = maxAccel / mag;
      ax *= s;
      ay *= s;
      az *= s;
    }

    const mass = item.body.mass();
    item.body.applyImpulse(
      {
        x: mass * ax * subDt,
        y: mass * ay * subDt,
        z: mass * az * subDt,
      },
      true
    );

    const targetYaw = this.joints[0] + this.joints[4];
    const qTarget = quatFromYaw(targetYaw);
    const qCur = item.body.rotation();
    const qErr = normalizeQuat(multiplyQuat(qTarget, conjugateQuat(qCur)));
    const sign = qErr.w >= 0 ? 1 : -1;
    const rx = 2 * sign * qErr.x;
    const ry = 2 * sign * qErr.y;
    const rz = 2 * sign * qErr.z;

    const w = item.body.angvel();
    const desiredWx = Math.max(-9, Math.min(9, rx * 16));
    const desiredWy = Math.max(-9, Math.min(9, ry * 16));
    const desiredWz = Math.max(-9, Math.min(9, rz * 16));
    const blend = Math.min(1, subDt * 24);
    item.body.setAngvel(
      {
        x: w.x + (desiredWx - w.x) * blend,
        y: w.y + (desiredWy - w.y) * blend,
        z: w.z + (desiredWz - w.z) * blend,
      },
      true
    );
  }

  private applyUserDragSpring(subDt: number): void {
    if (!this.userGrabbedId) {
      return;
    }
    const item = this.objects.get(this.userGrabbedId);
    if (!item) {
      this.userGrabbedId = null;
      return;
    }
    const p = item.body.translation();
    const v = item.body.linvel();
    const kp = 380;
    const kd = 28;
    const ax = kp * (this.userGrabTarget.x - p.x) - kd * v.x;
    const ay = kp * (this.userGrabTarget.y - p.y) - kd * v.y + 9.81;
    const az = kp * (this.userGrabTarget.z - p.z) - kd * v.z;
    const mass = item.body.mass();
    item.body.applyImpulse(
      {
        x: mass * Math.max(-95, Math.min(95, ax)) * subDt,
        y: mass * Math.max(-95, Math.min(95, ay)) * subDt,
        z: mass * Math.max(-95, Math.min(95, az)) * subDt,
      },
      true
    );
    const w = item.body.angvel();
    item.body.setAngvel({ x: w.x * 0.85, y: w.y * 0.85, z: w.z * 0.85 }, true);
  }

  step(dt = 1 / 30): void {
    if (this.disposed) {
      return;
    }
    const clampedDt = Math.max(1 / 240, Math.min(1 / 12, dt));
    const subSteps = Math.max(2, Math.min(6, Math.ceil(clampedDt / (1 / 120))));
    const subDt = clampedDt / subSteps;
    this.world.timestep = subDt;

    const maxArmSpeed = 2.8;
    const maxGripperSpeed = 10.5;

    for (let s = 0; s < subSteps; s++) {
      const prevFk = computeForwardKinematics(this.joints, this.effectiveJawHalfGap);

      const candidate = [...this.joints];
      for (let i = 0; i < 6; i++) {
        const limit = (i === 5 ? maxGripperSpeed : maxArmSpeed) * subDt;
        const diff = this.targetJoints[i] - this.joints[i];
        candidate[i] += Math.max(-limit, Math.min(limit, diff));
      }

      const candFk = computeForwardKinematics(candidate);
      const jawTipY =
        candFk.palmAnchor.y +
        candFk.tipAxis.y * (SO101_GEOMETRY.jawCenterLocalY + SO101_GEOMETRY.jawLength * 0.5);

      if (candFk.wrist.y < 0.036 || candFk.tip.y < 0.008 || jawTipY < 0.0025) {
        candidate[1] = Math.min(candidate[1], this.joints[1] - 0.008);
        candidate[2] = Math.min(candidate[2], this.joints[2] - 0.008);
      }
      this.joints = clampJoints(candidate);

      const cmdJawHalfGap = computeJawHalfGap(this.joints[5]);
      const baseFk = computeForwardKinematics(this.joints, cmdJawHalfGap);
      const gripperClosing = this.joints[5] < (GRIPPER_CLOSED + GRIPPER_OPEN) * 0.52;
      const gripperRelease = this.joints[5] > (GRIPPER_CLOSED + GRIPPER_OPEN) * 0.72;

      if (this.graspedObjectId) {
        const held = this.objects.get(this.graspedObjectId);
        if (!held || gripperRelease || this.userGrabbedId === this.graspedObjectId) {
          if (held) {
            held.grasped = false;
            if (gripperRelease && this.userGrabbedId !== this.graspedObjectId) {
              const v = held.body.linvel();
              const w = held.body.angvel();
              held.body.setLinvel({ x: v.x * 0.12, y: Math.min(0, v.y * 0.25), z: v.z * 0.12 }, true);
              held.body.setAngvel({ x: w.x * 0.35, y: w.y * 0.35, z: w.z * 0.35 }, true);
            }
          }
          this.graspedObjectId = null;
        }
      } else if (gripperClosing) {
        const candidateObj = this.findGraspableObjectInCavity(baseFk);
        if (candidateObj) {
          this.graspedObjectId = candidateObj.id;
          candidateObj.grasped = true;
        }
      }

      let physJawHalfGap = cmdJawHalfGap;
      if (this.graspedObjectId) {
        const held = this.objects.get(this.graspedObjectId);
        if (held) {
          const minContactHalfGap =
            held.size * 0.5 + SO101_GEOMETRY.jawThickness * 0.5 + 0.0012;
          physJawHalfGap = Math.max(cmdJawHalfGap, minContactHalfGap);
        }
      } else {
        const insideObj = this.findGraspableObjectInCavity(baseFk);
        if (insideObj) {
          const minContactHalfGap =
            insideObj.size * 0.5 + SO101_GEOMETRY.jawThickness * 0.5 + 0.0012;
          physJawHalfGap = Math.max(cmdJawHalfGap, minContactHalfGap);
        }
      }
      this.effectiveJawHalfGap = physJawHalfGap;

      const fk = computeForwardKinematics(this.joints, physJawHalfGap);
      const tipVel: Vec3 = {
        x: (fk.tip.x - prevFk.tip.x) / subDt,
        y: (fk.tip.y - prevFk.tip.y) / subDt,
        z: (fk.tip.z - prevFk.tip.z) / subDt,
      };

      this.palmBody.setNextKinematicTranslation(fk.palmCenter);
      this.palmBody.setNextKinematicRotation(fk.wristQuat);
      this.leftJawBody.setNextKinematicTranslation(fk.leftJaw);
      this.leftJawBody.setNextKinematicRotation(fk.wristQuat);
      this.rightJawBody.setNextKinematicTranslation(fk.rightJaw);
      this.rightJawBody.setNextKinematicRotation(fk.wristQuat);

      if (this.graspedObjectId) {
        const held = this.objects.get(this.graspedObjectId);
        if (held) {
          this.applyCompliantGrasp(held, fk, tipVel, subDt);
        }
      }

      this.applyUserDragSpring(subDt);
      this.world.step();

      for (const item of this.objects.values()) {
        const p = item.body.translation();
        if (p.y < -0.04 || !Number.isFinite(p.x) || !Number.isFinite(p.y) || !Number.isFinite(p.z)) {
          item.body.setTranslation({ x: 0, y: item.halfHeight + 0.005, z: 0.165 }, true);
          item.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
          item.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
        }
      }
    }

    this.stepCount += 1;
  }

  getObjectStates(): SceneObjectState[] {
    const out: SceneObjectState[] = [];
    for (const id of this.objectOrder) {
      const item = this.objects.get(id);
      if (!item) {
        continue;
      }
      const p = item.body.translation();
      const q = item.body.rotation();
      const v = item.body.linvel();
      out.push({
        id: item.id,
        label: item.label,
        shape: item.shape,
        color: item.color,
        size: item.size,
        position: { x: p.x, y: p.y, z: p.z },
        quaternion: { x: q.x, y: q.y, z: q.z, w: q.w },
        velocity: { x: v.x, y: v.y, z: v.z },
        grasped: item.grasped,
      });
    }
    return out;
  }

  evaluateGoal(): { success: boolean; goalDistance: number } {
    const targetObj = this.objects.get(this.spec.targetObjectId);
    if (!targetObj) {
      return { success: false, goalDistance: 1 };
    }
    const p = targetObj.body.translation();
    const v = targetObj.body.linvel();
    const dest = this.getDestinationPoint();
    const horizDist = Math.hypot(p.x - dest.x, p.z - dest.z);
    const speed = Math.hypot(v.x, v.y, v.z);

    if (this.spec.taskKind === 'stack') {
      const vertDist = Math.abs(p.y - dest.y);
      const totalDist = Math.hypot(horizDist, vertDist);
      const settled =
        !targetObj.grasped &&
        this.userGrabbedId !== targetObj.id &&
        horizDist < 0.028 &&
        vertDist < 0.014 &&
        speed < 0.14;
      return { success: settled, goalDistance: totalDist };
    }

    if (this.spec.taskKind === 'push') {
      const zone = this.zones.find((z) => z.id === this.spec.destinationZoneId);
      const tol = zone ? zone.radius * 0.96 : 0.038;
      return {
        success:
          this.userGrabbedId !== targetObj.id &&
          horizDist < tol &&
          p.y < targetObj.size * 0.85,
        goalDistance: horizDist,
      };
    }

    const zone = this.zones.find((z) => z.id === this.spec.destinationZoneId);
    const tol = zone ? zone.radius * 1.04 : 0.044;
    return {
      success:
        !targetObj.grasped &&
        this.userGrabbedId !== targetObj.id &&
        horizDist < tol &&
        p.y < targetObj.size * 0.88 &&
        speed < 0.16,
      goalDistance: horizDist,
    };
  }

  getTelemetry(): WorldTelemetry {
    const { success, goalDistance } = this.evaluateGoal();
    const fk = computeForwardKinematics(this.joints, this.effectiveJawHalfGap);
    return {
      joints: [...this.joints],
      objects: this.getObjectStates(),
      zones: this.zones.map((z) => ({ ...z, position: { ...z.position } })),
      success,
      goalDistance,
      tipPosition: fk.tip,
      physicsEngine: 'Rapier3D WASM',
      graspedObjectId: this.graspedObjectId,
    };
  }

  cloneState(): RapierPhysicsWorld {
    const copy = new RapierPhysicsWorld(this.spec);
    copy.clearDynamicObjects();
    copy.zones = this.zones.map((z) => ({ ...z, position: { ...z.position } }));
    copy.joints = [...this.joints];
    copy.targetJoints = [...this.targetJoints];
    copy.effectiveJawHalfGap = this.effectiveJawHalfGap;
    copy.stepCount = this.stepCount;

    for (const specObj of this.spec.objects) {
      const src = this.objects.get(specObj.id);
      if (!src) {
        continue;
      }
      const p = src.body.translation();
      const q = src.body.rotation();
      const v = src.body.linvel();
      const w = src.body.angvel();
      copy.spawnObject(
        specObj,
        { x: p.x, y: p.y, z: p.z },
        { x: q.x, y: q.y, z: q.z, w: q.w },
        { x: v.x, y: v.y, z: v.z }
      );
      const dst = copy.objects.get(specObj.id);
      if (dst) {
        dst.body.setAngvel({ x: w.x, y: w.y, z: w.z }, true);
        dst.grasped = src.grasped;
      }
    }

    copy.graspedObjectId = this.graspedObjectId;
    copy.teleportKinematicGripper();
    return copy;
  }

  createGoalPreviewWorld(): RapierPhysicsWorld {
    const preview = this.cloneState();
    preview.graspedObjectId = null;
    preview.userGrabbedId = null;
    for (const item of preview.objects.values()) {
      item.grasped = false;
      item.body.setLinvel({ x: 0, y: 0, z: 0 }, true);
      item.body.setAngvel({ x: 0, y: 0, z: 0 }, true);
    }

    const targetObj = preview.objects.get(preview.spec.targetObjectId);
    const dest = preview.getDestinationPoint();
    if (targetObj) {
      targetObj.body.setTranslation(
        {
          x: dest.x,
          y: preview.spec.taskKind === 'stack' ? dest.y + 0.0005 : targetObj.halfHeight + 0.0005,
          z: dest.z,
        },
        true
      );
      targetObj.body.setRotation({ x: 0, y: 0, z: 0, w: 1 }, true);
    }

    preview.setJointsImmediate(getHomeJoints());
    preview.world.timestep = 1 / 120;
    for (let i = 0; i < 4; i++) {
      preview.world.step();
    }
    return preview;
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.objects.clear();
    this.objectOrder = [];
    this.world.free();
  }
}
