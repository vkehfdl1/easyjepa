export const OBS_SIZE = 64;
export const LATENT_DIM = 128;
export const ACTION_CHUNK_SIZE = 8;
export const JOINT_COUNT = 6;

export interface Vec3 {
  x: number;
  y: number;
  z: number;
}

export interface Quat {
  x: number;
  y: number;
  z: number;
  w: number;
}

export type ObjectShape = 'cube' | 'cylinder';
export type TaskKind = 'pick_place' | 'stack' | 'push';
export type RegularizerMode = 'sadl' | 'sigreg' | 'vanilla';
export type ControlMode = 'intact' | 'cem';
export type ArenaMode = 'single' | 'compare';
export type BenchId = 'primary' | 'left';

export interface SceneObjectState {
  id: string;
  label: string;
  shape: ObjectShape;
  color: string;
  size: number;
  position: Vec3;
  quaternion: Quat;
  velocity: Vec3;
  grasped: boolean;
}

export interface GoalZone {
  id: string;
  label: string;
  color: string;
  position: Vec3;
  radius: number;
}

export interface SceneObjectSpec {
  id: string;
  label: string;
  shape: ObjectShape;
  color: string;
  size: number;
  spawnCenter: Vec3;
  spawnJitterX: number;
  spawnJitterZ: number;
}

export interface SceneSpec {
  id: string;
  name: string;
  subtitle: string;
  goalText: string;
  taskKind: TaskKind;
  targetObjectId: string;
  destinationZoneId?: string;
  destinationObjectId?: string;
  objects: SceneObjectSpec[];
  zones: GoalZone[];
}

export interface DualCameraObservation {
  overhead: Float32Array;
  wrist: Float32Array;
}

export interface EpisodeStep {
  obs: DualCameraObservation;
  state: number[];
  action: number[];
}

export interface DemoEpisode {
  id: string;
  taskName: string;
  goalText: string;
  source: 'auto' | 'human-correction' | 'self-play';
  rating: 'good' | 'bad' | 'unrated';
  success: boolean;
  steps: EpisodeStep[];
  goalObs: DualCameraObservation;
  goalState: number[];
  createdAt: number;
}

export interface EpochMetrics {
  epoch: number;
  totalLoss: number;
  fwdLoss: number;
  localActionLoss: number;
  goalActionLoss: number;
  regLoss: number;
  sadlDeficit: number;
  encoderRank: number;
  projectorRank: number;
  encoderSupply: number;
  projectorDemand: number;
  collapseWarning: boolean;
}

export interface EnergyGridSample {
  x: number;
  z: number;
  energy: number;
}

export interface PolicyStepResult {
  action: number[];
  actionChunk: number[][];
  predictedFutureJoints: number[][];
  latencyMs: number;
  latentDistance: number;
  imaginedOverhead: Float32Array;
  cemCandidateSequences?: number[][][];
  energyGrid?: EnergyGridSample[];
}

export interface WorldTelemetry {
  joints: number[];
  objects: SceneObjectState[];
  zones: GoalZone[];
  success: boolean;
  goalDistance: number;
  tipPosition: Vec3;
  physicsEngine: string;
  graspedObjectId: string | null;
}

export interface EngineHealth {
  ok: boolean;
  device: 'mps' | 'cuda' | 'cpu' | string;
  physics: 'mujoco' | string;
  mujocoVersion: string;
  torchVersion: string;
  checkpoints: string[];
  activeTask: TaskKind;
  arenaMode: ArenaMode;
}

export interface BenchState {
  joints: number[];
  jawHalfGap: number;
  objects: SceneObjectState[];
  zones: GoalZone[];
  success: boolean;
  goalDistance: number;
  tipPosition: Vec3;
  graspedObjectId: string | null;
}

export interface ModelSummary {
  ready: boolean;
  regularizer: RegularizerMode;
  parameterCount: number;
  trainedEpochs: number;
  device: string;
  latestMetrics: EpochMetrics | null;
  evalSuccessRate?: number;
}

export interface ArenaStatePayload {
  taskKind: TaskKind;
  goalText: string;
  arenaMode: ArenaMode;
  primary: BenchState;
  left?: BenchState;
  primarySummary: ModelSummary;
  leftSummary?: ModelSummary;
}

export interface StepPayload {
  bench: BenchState;
  latencyMs: number;
  latentDistance: number;
  predictedFutureJoints: number[][];
  cemCandidateSequences?: number[][][];
  energyGrid?: EnergyGridSample[];
  overheadRgbB64?: string;
  wristRgbB64?: string;
  imaginedRgbB64?: string;
}

export interface SceneInitRequest {
  taskKind: TaskKind;
  goalText?: string;
  arenaMode?: ArenaMode;
  randomize?: boolean;
  jitterScale?: number;
}

export interface SceneResetRequest {
  randomize?: boolean;
  jitterScale?: number;
  identicalCompare?: boolean;
}

export interface SceneGoalRequest {
  x: number;
  z: number;
  bench?: BenchId;
}

export interface SceneObjectRequest {
  objectId: string;
  position: Vec3;
  velocity?: Vec3;
  grabbed?: boolean;
  bench?: BenchId;
}

export interface PolicyLoadRequest {
  taskKind: TaskKind;
  regularizer?: RegularizerMode;
  bench?: BenchId;
}

export interface PolicyLoadResponse {
  loaded: boolean;
  metrics: EpochMetrics[];
  summary: ModelSummary;
}

export interface PolicyStepRequest {
  controlMode: ControlMode;
  includeEnergyGrid?: boolean;
  includeVision?: boolean;
  bench?: BenchId | 'both';
}

export interface PolicyStepResponse {
  primary: StepPayload;
  left?: StepPayload;
}

export interface TrainStartRequest {
  taskKind: TaskKind;
  regularizer: RegularizerMode;
  numDemos?: number;
  epochs?: number;
  compareVanilla?: boolean;
}

export interface DaggerRequest {
  epochs?: number;
}

export interface TrainStageEvent {
  stage: string;
  message: string;
  progress?: number;
  bench?: BenchId;
  current?: number;
  total?: number;
}

export interface TrainEpochEvent {
  bench?: BenchId;
  regularizer?: RegularizerMode;
  epoch: number;
  totalEpochs: number;
  metrics: EpochMetrics;
  progress?: number;
}

export interface TrainDoneEvent {
  taskKind?: TaskKind;
  regularizer?: RegularizerMode;
  state?: ArenaStatePayload;
  primarySummary?: ModelSummary;
  leftSummary?: ModelSummary;
  metrics?: EpochMetrics[];
  leftMetrics?: EpochMetrics[];
  evalSuccessRate?: number;
  stopped?: boolean;
}

export interface DaggerProgressEvent {
  stage?: string;
  message: string;
  epoch?: number;
  totalEpochs?: number;
  metrics?: EpochMetrics;
  progress?: number;
}

export interface DaggerDoneEvent {
  state?: ArenaStatePayload;
  summary?: ModelSummary;
  metrics?: EpochMetrics[];
  recovered?: boolean;
}
