import * as tf from '@tensorflow/tfjs';
import {
  ACTION_CHUNK_SIZE,
  ControlMode,
  DemoEpisode,
  DualCameraObservation,
  EnergyGridSample,
  EpochMetrics,
  JOINT_COUNT,
  LATENT_DIM,
  OBS_SIZE,
  PolicyStepResult,
  RegularizerMode,
} from '@/lib/contracts';
import {
  GRIPPER_OPEN,
  denormalizeJoints,
  normalizeJoints,
  solveSO101IK,
} from '@/sim/so101Kinematics';
import {
  IntactJepaWeightsBundle,
  SerializedTensorWeight,
} from '@/jepa/hardwareBridge';

export interface TrainOptions {
  epochs?: number;
  batchSize?: number;
  learningRate?: number;
  fresh?: boolean;
  yieldEveryEpochs?: number;
  onEpoch?: (metrics: EpochMetrics, progress: number) => void;
  signal?: AbortSignal;
}

export interface PredictOptions {
  obs: DualCameraObservation;
  state: number[];
  goalObs: DualCameraObservation;
  goalState: number[];
  prevAction?: number[];
  controlMode?: ControlMode;
  includeEnergyGrid?: boolean;
  includeImagined?: boolean;
}

export interface EnergyGridConfig {
  xMin: number;
  xMax: number;
  zMin: number;
  zMax: number;
  yHeight: number;
  gridSize: number;
  ikToNormalizedJoints?: (x: number, y: number, z: number) => number[];
}

export interface EngineSummary {
  backend: string;
  regularizer: RegularizerMode;
  trained: boolean;
  epochsTrained: number;
  latestMetrics: EpochMetrics | null;
  numTensors: number;
}

interface EncoderWeights {
  conv1W: tf.Variable;
  conv1B: tf.Variable;
  conv2W: tf.Variable;
  conv2B: tf.Variable;
  conv3W: tf.Variable;
  conv3B: tf.Variable;
  prop1W: tf.Variable;
  prop1B: tf.Variable;
  prop2W: tf.Variable;
  prop2B: tf.Variable;
  fus1W: tf.Variable;
  fus1B: tf.Variable;
  fus2W: tf.Variable;
  fus2B: tf.Variable;
}

interface ProjectorWeights {
  proj1W: tf.Variable;
  proj1B: tf.Variable;
  proj2W: tf.Variable;
  proj2B: tf.Variable;
  bnGamma: tf.Variable;
  bnBeta: tf.Variable;
  bnRunningMean: tf.Variable;
  bnRunningVar: tf.Variable;
}

interface PredictorWeights {
  fwd1W: tf.Variable;
  fwd1B: tf.Variable;
  fwdLnGamma: tf.Variable;
  fwdLnBeta: tf.Variable;
  fwd2W: tf.Variable;
  fwd2B: tf.Variable;
  fwd3W: tf.Variable;
  fwd3B: tf.Variable;
}

interface IntactWeights {
  act1W: tf.Variable;
  act1B: tf.Variable;
  actLnGamma: tf.Variable;
  actLnBeta: tf.Variable;
  act2W: tf.Variable;
  act2B: tf.Variable;
  act3W: tf.Variable;
  act3B: tf.Variable;
}

interface DecoderWeights {
  dec1W: tf.Variable;
  dec1B: tf.Variable;
  dec2W: tf.Variable;
  dec2B: tf.Variable;
}

interface JointProbeWeights {
  jp1W: tf.Variable;
  jp1B: tf.Variable;
  jp2W: tf.Variable;
  jp2B: tf.Variable;
}

interface IndexedTransition {
  episodeIndex: number;
  obsOver: Float32Array;
  obsWrist: Float32Array;
  state: number[];
  nextOver: Float32Array;
  nextWrist: Float32Array;
  nextState: number[];
  next2Over: Float32Array;
  next2Wrist: Float32Array;
  next2State: number[];
  prevAction: number[];
  actionChunk: number[];
}

interface EpisodeGoalRecord {
  goalOver: Float32Array;
  goalWrist: Float32Array;
  goalState: number[];
}

interface StepLossScalars {
  fwd?: tf.Scalar;
  local?: tf.Scalar;
  goal?: tf.Scalar;
  reg?: tf.Scalar;
  batchMean?: tf.Tensor1D;
  batchVar?: tf.Tensor1D;
}

interface PredictOutputTensors {
  chunkTensor: tf.Tensor3D;
  futureJointsStacked: tf.Tensor2D;
  latentDistTensor: tf.Tensor1D;
  imaginedTensor: tf.Tensor1D | null;
  cemElitesTensor: tf.Tensor3D | null;
  energyTensor: tf.Tensor1D | null;
}

interface FrozenStage2Tables {
  zAll: tf.Tensor2D;
  zNextAll: tf.Tensor2D;
  zNext2All: tf.Tensor2D;
  zGoalAll: tf.Tensor2D;
  epIndexAll: tf.Tensor1D;
  stateAll: tf.Tensor2D;
  prevActionAll: tf.Tensor2D;
  actionChunkAll: tf.Tensor3D;
  lowResOverAll: tf.Tensor4D;
  dispose: () => void;
}

interface RepresentationStats {
  encoderRank: number;
  projectorRank: number;
  encoderSupply: number;
  projectorDemand: number;
  sadlDeficit: number;
  collapseWarning: boolean;
}

interface LearningRateHolder {
  learningRate: number;
}

const EMA_TAU = 0.96;
const BN_MOMENTUM = 0.9;
const PIXEL_FLOATS = OBS_SIZE * OBS_SIZE * 3;
const SPATIAL12_CELLS = 144;
const SPATIAL_CELLS = 36;
const CONV2_CHANNELS = 16;
const CONV3_CHANNELS = 20;
const PROPRIO_DIM = 32;
const VIS_CAM_DIM = CONV2_CHANNELS * 2 + CONV3_CHANNELS * 3;
const FUSION_IN_DIM = VIS_CAM_DIM * 2 + PROPRIO_DIM;
const DECODER_RES = 16;
const DECODER_OUT_DIM = DECODER_RES * DECODER_RES * 3;
const ACTION_CHUNK_FLOATS = ACTION_CHUNK_SIZE * JOINT_COUNT;

let nextEngineInstanceId = 1;
let backendInitPromise: Promise<string> | null = null;
let activeBackendName = 'cpu';

const stopGradientOp = tf.customGrad((x: tf.Tensor | tf.GradSaveFunc) => {
  const tensor = x as tf.Tensor;
  return {
    value: tensor.clone(),
    gradFunc: (dy: tf.Tensor) => tf.zerosLike(dy),
  };
});

function stopGradient<T extends tf.Tensor>(tensor: T): T {
  return stopGradientOp(tensor) as T;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function yieldToEventLoop(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof window !== 'undefined' && typeof window.requestAnimationFrame === 'function') {
      window.requestAnimationFrame(() => resolve());
    } else {
      setTimeout(resolve, 0);
    }
  });
}

function defaultSO101NormalizedIK(x: number, y: number, z: number): number[] {
  const radJoints = solveSO101IK({ x, y, z }, Math.PI, 0, GRIPPER_OPEN);
  return normalizeJoints(radJoints);
}

function computeEffectiveRankFromSymmetricCovariance(
  covData: Float32Array | Int32Array | Uint8Array,
  dim: number
): number {
  const a = new Float64Array(dim * dim);
  for (let i = 0; i < dim; i++) {
    for (let j = i; j < dim; j++) {
      const avg = 0.5 * (covData[i * dim + j] + covData[j * dim + i]);
      a[i * dim + j] = avg;
      a[j * dim + i] = avg;
    }
  }

  for (let sweep = 0; sweep < 12; sweep++) {
    let maxOff = 0;
    for (let p = 0; p < dim - 1; p++) {
      for (let q = p + 1; q < dim; q++) {
        const apq = a[p * dim + q];
        const absApq = Math.abs(apq);
        if (absApq > maxOff) {
          maxOff = absApq;
        }
        if (absApq < 1e-9) {
          continue;
        }
        const app = a[p * dim + p];
        const aqq = a[q * dim + q];
        const tau = (aqq - app) / (2 * apq);
        const t =
          tau >= 0
            ? 1 / (tau + Math.sqrt(1 + tau * tau))
            : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;

        a[p * dim + p] = app - t * apq;
        a[q * dim + q] = aqq + t * apq;
        a[p * dim + q] = 0;
        a[q * dim + p] = 0;

        for (let r = 0; r < dim; r++) {
          if (r === p || r === q) {
            continue;
          }
          const arp = a[r * dim + p];
          const arq = a[r * dim + q];
          const nrp = c * arp - s * arq;
          const nrq = s * arp + c * arq;
          a[r * dim + p] = nrp;
          a[p * dim + r] = nrp;
          a[r * dim + q] = nrq;
          a[q * dim + r] = nrq;
        }
      }
    }
    if (maxOff < 1e-7) {
      break;
    }
  }

  let sum = 0;
  const eigs = new Float64Array(dim);
  for (let i = 0; i < dim; i++) {
    const val = Math.max(0, a[i * dim + i]);
    eigs[i] = val;
    sum += val;
  }
  if (sum <= 1e-12) {
    return 1;
  }

  let entropy = 0;
  for (let i = 0; i < dim; i++) {
    const p = eigs[i] / sum;
    if (p > 1e-12) {
      entropy -= p * Math.log(p);
    }
  }
  return clamp(Math.exp(entropy), 1, dim);
}

function createSpatialGridTensors(side: number): { gridX: tf.Tensor3D; gridY: tf.Tensor3D } {
  const cells = side * side;
  const gx = new Float32Array(cells);
  const gy = new Float32Array(cells);
  let idx = 0;
  for (let row = 0; row < side; row++) {
    const yVal = -1 + (2 * row) / (side - 1);
    for (let col = 0; col < side; col++) {
      const xVal = -1 + (2 * col) / (side - 1);
      gx[idx] = xVal;
      gy[idx] = yVal;
      idx += 1;
    }
  }
  return {
    gridX: tf.tensor3d(gx, [1, 1, cells]),
    gridY: tf.tensor3d(gy, [1, 1, cells]),
  };
}

function createChunkJointWeights(): tf.Tensor3D {
  const stepWeights = [1.45, 1.3, 1.0, 0.75];
  const jointScale = [1.05, 1.05, 1.05, 1.0, 0.8, 1.6];
  const values = new Float32Array(ACTION_CHUNK_SIZE * JOINT_COUNT);
  let total = 0;
  let offset = 0;
  for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
    for (let j = 0; j < JOINT_COUNT; j++) {
      const w = stepWeights[k] * jointScale[j];
      values[offset++] = w;
      total += w;
    }
  }
  const meanScale = (ACTION_CHUNK_SIZE * JOINT_COUNT) / total;
  for (let i = 0; i < values.length; i++) {
    values[i] *= meanScale;
  }
  return tf.tensor3d(values, [1, ACTION_CHUNK_SIZE, JOINT_COUNT]);
}

function makeVar(
  name: string,
  shape: number[],
  stddev: number,
  trainable: boolean,
  initKind: 'normal' | 'zeros' | 'ones' = 'normal'
): tf.Variable {
  const initial = tf.tidy(() => {
    if (initKind === 'zeros') {
      return tf.zeros(shape, 'float32');
    }
    if (initKind === 'ones') {
      return tf.ones(shape, 'float32');
    }
    return tf.randomNormal(shape, 0, stddev, 'float32');
  });
  const variable = tf.variable(initial, trainable, name, 'float32');
  initial.dispose();
  return variable;
}

function cloneVarAsNonTrainable(name: string, source: tf.Variable): tf.Variable {
  const copied = tf.tidy(() => source.clone());
  const variable = tf.variable(copied, false, name, 'float32');
  copied.dispose();
  return variable;
}

function applyLayerNorm(x: tf.Tensor2D, gamma: tf.Variable, beta: tf.Variable): tf.Tensor2D {
  const mean = tf.mean(x, -1, true);
  const variance = tf.mean(tf.square(tf.sub(x, mean)), -1, true);
  const norm = tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, 1e-5)));
  return tf.add(tf.mul(norm, gamma), beta) as tf.Tensor2D;
}

function computeCovarianceTensor(x: tf.Tensor2D): tf.Tensor2D {
  const batchSize = Math.max(1, x.shape[0] - 1);
  const mean = tf.mean(x, 0, true);
  const centered = tf.sub(x, mean);
  return tf.div(tf.matMul(centered, centered, true, false), batchSize) as tf.Tensor2D;
}

function computeCorrelationTensor(x: tf.Tensor2D): tf.Tensor2D {
  const batchSize = Math.max(1, x.shape[0] - 1);
  const mean = tf.mean(x, 0, true);
  const centered = tf.sub(x, mean);
  const std = tf.sqrt(tf.add(tf.mean(tf.square(centered), 0, true), 1e-4));
  const normed = tf.div(centered, std);
  return tf.div(tf.matMul(normed, normed, true, false), batchSize) as tf.Tensor2D;
}

function computeParticipationRatio(cov: tf.Tensor2D, eye: tf.Tensor2D): tf.Scalar {
  const trace = tf.sum(tf.mul(cov, eye));
  const sqNorm = tf.sum(tf.square(cov));
  return tf.div(tf.square(trace), tf.add(sqNorm, 1e-6)) as tf.Scalar;
}

function computeOffDiagonalPenalty(mat: tf.Tensor2D, eye: tf.Tensor2D): tf.Scalar {
  const off = tf.mul(mat, tf.sub(1, eye));
  return tf.div(tf.sum(tf.square(off)), mat.shape[0]) as tf.Scalar;
}

function safeL2Norm(x: tf.Tensor, axis: number, keepDims = false): tf.Tensor {
  return tf.sqrt(tf.add(tf.sum(tf.square(x), axis, keepDims), 1e-8));
}

export class IntactJepaEngine {
  private readonly instanceId: number;
  private regularizer: RegularizerMode;
  private encoder!: EncoderWeights;
  private projector!: ProjectorWeights;
  private targetEncoder!: EncoderWeights;
  private targetProjector!: ProjectorWeights;
  private predictor!: PredictorWeights;
  private intact!: IntactWeights;
  private decoder!: DecoderWeights;
  private jointProbe!: JointProbeWeights;
  private optimizer!: tf.AdamOptimizer;

  private grid12X!: tf.Tensor3D;
  private grid12Y!: tf.Tensor3D;
  private gridX!: tf.Tensor3D;
  private gridY!: tf.Tensor3D;
  private eyeLatent!: tf.Tensor2D;
  private chunkJointWeights!: tf.Tensor3D;

  private gridConfig: EnergyGridConfig;
  private energyGridCoords: Array<{ x: number; z: number }> = [];
  private energyGridActionsTensor: tf.Tensor2D | null = null;

  private cachedGoalObsRef: DualCameraObservation | null = null;
  private cachedGoalLatent: tf.Tensor2D | null = null;
  private weightsVersion = 0;
  private cachedGoalWeightsVersion = -1;

  private trained = false;
  private metricsHistory: EpochMetrics[] = [];
  private disposed = false;

  constructor(regularizer: RegularizerMode = 'sadl', gridConfig?: Partial<EnergyGridConfig>) {
    this.instanceId = nextEngineInstanceId++;
    this.regularizer = regularizer;
    this.gridConfig = {
      xMin: gridConfig?.xMin ?? -0.175,
      xMax: gridConfig?.xMax ?? 0.175,
      zMin: gridConfig?.zMin ?? 0.065,
      zMax: gridConfig?.zMax ?? 0.255,
      yHeight: gridConfig?.yHeight ?? 0.042,
      gridSize: gridConfig?.gridSize ?? 5,
      ikToNormalizedJoints: gridConfig?.ikToNormalizedJoints,
    };
    this.allocateStaticTensors();
    this.allocateWeights();
    this.rebuildEnergyGridTensor();
  }

  public static async ensureBackend(): Promise<string> {
    if (backendInitPromise) {
      return backendInitPromise;
    }
    backendInitPromise = (async () => {
      if (typeof window !== 'undefined' && typeof navigator !== 'undefined' && 'gpu' in navigator) {
        try {
          await import('@tensorflow/tfjs-backend-webgpu');
          await tf.setBackend('webgpu');
          await tf.ready();
          const probe = tf.add(tf.scalar(1), tf.scalar(2));
          await probe.data();
          probe.dispose();
          activeBackendName = tf.getBackend();
          return activeBackendName;
        } catch {
        }
      }

      if (typeof window !== 'undefined') {
        try {
          await tf.setBackend('webgl');
          await tf.ready();
          const probe = tf.add(tf.scalar(1), tf.scalar(2));
          await probe.data();
          probe.dispose();
          activeBackendName = tf.getBackend();
          return activeBackendName;
        } catch {
        }
      }

      await tf.setBackend('cpu');
      await tf.ready();
      activeBackendName = tf.getBackend();
      return activeBackendName;
    })();
    return backendInitPromise;
  }

  public async init(): Promise<string> {
    return IntactJepaEngine.ensureBackend();
  }

  public getBackend(): string {
    return activeBackendName;
  }

  public getRegularizer(): RegularizerMode {
    return this.regularizer;
  }

  public setRegularizer(mode: RegularizerMode, resetWeights = false): void {
    this.regularizer = mode;
    if (resetWeights) {
      this.reset(mode);
    }
  }

  public isTrained(): boolean {
    return this.trained;
  }

  public getMetricsHistory(): EpochMetrics[] {
    return this.metricsHistory.slice();
  }

  public getLatestMetrics(): EpochMetrics | null {
    return this.metricsHistory.length > 0
      ? this.metricsHistory[this.metricsHistory.length - 1]
      : null;
  }

  public getSummary(): EngineSummary {
    return {
      backend: activeBackendName,
      regularizer: this.regularizer,
      trained: this.trained,
      epochsTrained: this.metricsHistory.length,
      latestMetrics: this.getLatestMetrics(),
      numTensors: tf.memory().numTensors,
    };
  }

  public setEnergyGridConfig(config: Partial<EnergyGridConfig>): void {
    this.gridConfig = {
      ...this.gridConfig,
      ...config,
    };
    this.rebuildEnergyGridTensor();
  }

  public reset(regularizer?: RegularizerMode): void {
    if (regularizer) {
      this.regularizer = regularizer;
    }
    this.invalidateGoalCache();
    this.disposeWeights();
    this.weightsVersion += 1;
    this.allocateWeights();
    this.trained = false;
    this.metricsHistory = [];
  }

  private allocateStaticTensors(): void {
    const grid12 = createSpatialGridTensors(12);
    this.grid12X = grid12.gridX;
    this.grid12Y = grid12.gridY;
    const grid6 = createSpatialGridTensors(6);
    this.gridX = grid6.gridX;
    this.gridY = grid6.gridY;
    this.eyeLatent = tf.eye(LATENT_DIM, LATENT_DIM, undefined, 'float32') as tf.Tensor2D;
    this.chunkJointWeights = createChunkJointWeights();
  }

  private createEncoderWeights(prefix: string, trainable: boolean): EncoderWeights {
    return {
      conv1W: makeVar(`${prefix}_conv1W`, [3, 3, 3, 8], Math.sqrt(2 / 27), trainable),
      conv1B: makeVar(`${prefix}_conv1B`, [8], 0, trainable, 'zeros'),
      conv2W: makeVar(`${prefix}_conv2W`, [3, 3, 8, CONV2_CHANNELS], Math.sqrt(2 / 72), trainable),
      conv2B: makeVar(`${prefix}_conv2B`, [CONV2_CHANNELS], 0, trainable, 'zeros'),
      conv3W: makeVar(`${prefix}_conv3W`, [3, 3, CONV2_CHANNELS, CONV3_CHANNELS], Math.sqrt(2 / 144), trainable),
      conv3B: makeVar(`${prefix}_conv3B`, [CONV3_CHANNELS], 0, trainable, 'zeros'),
      prop1W: makeVar(`${prefix}_prop1W`, [JOINT_COUNT, PROPRIO_DIM], Math.sqrt(2 / JOINT_COUNT), trainable),
      prop1B: makeVar(`${prefix}_prop1B`, [PROPRIO_DIM], 0, trainable, 'zeros'),
      prop2W: makeVar(`${prefix}_prop2W`, [PROPRIO_DIM, PROPRIO_DIM], Math.sqrt(2 / PROPRIO_DIM), trainable),
      prop2B: makeVar(`${prefix}_prop2B`, [PROPRIO_DIM], 0, trainable, 'zeros'),
      fus1W: makeVar(`${prefix}_fus1W`, [FUSION_IN_DIM, 128], Math.sqrt(2 / FUSION_IN_DIM), trainable),
      fus1B: makeVar(`${prefix}_fus1B`, [128], 0, trainable, 'zeros'),
      fus2W: makeVar(`${prefix}_fus2W`, [128, LATENT_DIM], Math.sqrt(2.4 / 128), trainable),
      fus2B: makeVar(`${prefix}_fus2B`, [LATENT_DIM], 0, trainable, 'zeros'),
    };
  }

  private createProjectorWeights(prefix: string, trainable: boolean): ProjectorWeights {
    return {
      proj1W: makeVar(`${prefix}_proj1W`, [LATENT_DIM, 64], Math.sqrt(2 / LATENT_DIM), trainable),
      proj1B: makeVar(`${prefix}_proj1B`, [64], 0, trainable, 'zeros'),
      proj2W: makeVar(`${prefix}_proj2W`, [64, LATENT_DIM], Math.sqrt(1.5 / 64), trainable),
      proj2B: makeVar(`${prefix}_proj2B`, [LATENT_DIM], 0, trainable, 'zeros'),
      bnGamma: makeVar(`${prefix}_bnGamma`, [LATENT_DIM], 0, trainable, 'ones'),
      bnBeta: makeVar(`${prefix}_bnBeta`, [LATENT_DIM], 0, trainable, 'zeros'),
      bnRunningMean: makeVar(`${prefix}_bnRunningMean`, [LATENT_DIM], 0, false, 'zeros'),
      bnRunningVar: makeVar(`${prefix}_bnRunningVar`, [LATENT_DIM], 0, false, 'ones'),
    };
  }

  private cloneEncoderAsTarget(prefix: string, src: EncoderWeights): EncoderWeights {
    return {
      conv1W: cloneVarAsNonTrainable(`${prefix}_conv1W`, src.conv1W),
      conv1B: cloneVarAsNonTrainable(`${prefix}_conv1B`, src.conv1B),
      conv2W: cloneVarAsNonTrainable(`${prefix}_conv2W`, src.conv2W),
      conv2B: cloneVarAsNonTrainable(`${prefix}_conv2B`, src.conv2B),
      conv3W: cloneVarAsNonTrainable(`${prefix}_conv3W`, src.conv3W),
      conv3B: cloneVarAsNonTrainable(`${prefix}_conv3B`, src.conv3B),
      prop1W: cloneVarAsNonTrainable(`${prefix}_prop1W`, src.prop1W),
      prop1B: cloneVarAsNonTrainable(`${prefix}_prop1B`, src.prop1B),
      prop2W: cloneVarAsNonTrainable(`${prefix}_prop2W`, src.prop2W),
      prop2B: cloneVarAsNonTrainable(`${prefix}_prop2B`, src.prop2B),
      fus1W: cloneVarAsNonTrainable(`${prefix}_fus1W`, src.fus1W),
      fus1B: cloneVarAsNonTrainable(`${prefix}_fus1B`, src.fus1B),
      fus2W: cloneVarAsNonTrainable(`${prefix}_fus2W`, src.fus2W),
      fus2B: cloneVarAsNonTrainable(`${prefix}_fus2B`, src.fus2B),
    };
  }

  private cloneProjectorAsTarget(prefix: string, src: ProjectorWeights): ProjectorWeights {
    return {
      proj1W: cloneVarAsNonTrainable(`${prefix}_proj1W`, src.proj1W),
      proj1B: cloneVarAsNonTrainable(`${prefix}_proj1B`, src.proj1B),
      proj2W: cloneVarAsNonTrainable(`${prefix}_proj2W`, src.proj2W),
      proj2B: cloneVarAsNonTrainable(`${prefix}_proj2B`, src.proj2B),
      bnGamma: cloneVarAsNonTrainable(`${prefix}_bnGamma`, src.bnGamma),
      bnBeta: cloneVarAsNonTrainable(`${prefix}_bnBeta`, src.bnBeta),
      bnRunningMean: cloneVarAsNonTrainable(`${prefix}_bnRunningMean`, src.bnRunningMean),
      bnRunningVar: cloneVarAsNonTrainable(`${prefix}_bnRunningVar`, src.bnRunningVar),
    };
  }

  private allocateWeights(): void {
    const p = `jepa_${this.instanceId}_${this.weightsVersion}`;
    this.encoder = this.createEncoderWeights(`${p}_enc`, true);
    this.projector = this.createProjectorWeights(`${p}_proj`, true);
    this.targetEncoder = this.cloneEncoderAsTarget(`${p}_tenc`, this.encoder);
    this.targetProjector = this.cloneProjectorAsTarget(`${p}_tproj`, this.projector);

    this.predictor = {
      fwd1W: makeVar(`${p}_fwd1W`, [LATENT_DIM + JOINT_COUNT, 96], Math.sqrt(2 / (LATENT_DIM + JOINT_COUNT)), true),
      fwd1B: makeVar(`${p}_fwd1B`, [96], 0, true, 'zeros'),
      fwdLnGamma: makeVar(`${p}_fwdLnGamma`, [96], 0, true, 'ones'),
      fwdLnBeta: makeVar(`${p}_fwdLnBeta`, [96], 0, true, 'zeros'),
      fwd2W: makeVar(`${p}_fwd2W`, [96, 96], Math.sqrt(2 / 96), true),
      fwd2B: makeVar(`${p}_fwd2B`, [96], 0, true, 'zeros'),
      fwd3W: makeVar(`${p}_fwd3W`, [96, LATENT_DIM], 0.04, true),
      fwd3B: makeVar(`${p}_fwd3B`, [LATENT_DIM], 0, true, 'zeros'),
    };

    const intactIn = LATENT_DIM * 3 + JOINT_COUNT;
    this.intact = {
      act1W: makeVar(`${p}_act1W`, [intactIn, 160], Math.sqrt(2 / intactIn), true),
      act1B: makeVar(`${p}_act1B`, [160], 0, true, 'zeros'),
      actLnGamma: makeVar(`${p}_actLnGamma`, [160], 0, true, 'ones'),
      actLnBeta: makeVar(`${p}_actLnBeta`, [160], 0, true, 'zeros'),
      act2W: makeVar(`${p}_act2W`, [160, 112], Math.sqrt(2 / 160), true),
      act2B: makeVar(`${p}_act2B`, [112], 0, true, 'zeros'),
      act3W: makeVar(`${p}_act3W`, [112, ACTION_CHUNK_FLOATS], Math.sqrt(1 / 112), true),
      act3B: makeVar(`${p}_act3B`, [ACTION_CHUNK_FLOATS], 0, true, 'zeros'),
    };

    this.decoder = {
      dec1W: makeVar(`${p}_dec1W`, [LATENT_DIM, 96], Math.sqrt(2 / LATENT_DIM), true),
      dec1B: makeVar(`${p}_dec1B`, [96], 0, true, 'zeros'),
      dec2W: makeVar(`${p}_dec2W`, [96, DECODER_OUT_DIM], Math.sqrt(1.5 / 96), true),
      dec2B: makeVar(`${p}_dec2B`, [DECODER_OUT_DIM], 0, true, 'zeros'),
    };

    this.jointProbe = {
      jp1W: makeVar(`${p}_jp1W`, [LATENT_DIM, 48], Math.sqrt(2 / LATENT_DIM), true),
      jp1B: makeVar(`${p}_jp1B`, [48], 0, true, 'zeros'),
      jp2W: makeVar(`${p}_jp2W`, [48, JOINT_COUNT], Math.sqrt(1 / 48), true),
      jp2B: makeVar(`${p}_jp2B`, [JOINT_COUNT], 0, true, 'zeros'),
    };

    this.optimizer = tf.train.adam(0.0028);
  }

  private setOptimizerLearningRate(opt: tf.AdamOptimizer, lr: number): void {
    (opt as unknown as LearningRateHolder).learningRate = lr;
  }

  private getAllNamedVariables(): Array<{ key: string; variable: tf.Variable }> {
    const entries: Array<{ key: string; variable: tf.Variable }> = [];
    const pushRecord = (prefix: string, rec: object) => {
      for (const [k, v] of Object.entries(rec)) {
        entries.push({ key: `${prefix}.${k}`, variable: v as tf.Variable });
      }
    };
    pushRecord('encoder', this.encoder);
    pushRecord('projector', this.projector);
    pushRecord('targetEncoder', this.targetEncoder);
    pushRecord('targetProjector', this.targetProjector);
    pushRecord('predictor', this.predictor);
    pushRecord('intact', this.intact);
    pushRecord('decoder', this.decoder);
    pushRecord('jointProbe', this.jointProbe);
    return entries;
  }

  private getTrainableVariables(): tf.Variable[] {
    return this.getAllNamedVariables()
      .map((entry) => entry.variable)
      .filter((v) => v.trainable);
  }

  private getStage2HeadVariables(): tf.Variable[] {
    const vars: tf.Variable[] = [];
    const pushRecord = (rec: object) => {
      for (const v of Object.values(rec)) {
        const variable = v as tf.Variable;
        if (variable.trainable) {
          vars.push(variable);
        }
      }
    };
    pushRecord(this.predictor);
    pushRecord(this.intact);
    pushRecord(this.decoder);
    pushRecord(this.jointProbe);
    return vars;
  }

  private disposeWeights(): void {
    if (this.encoder) {
      for (const entry of this.getAllNamedVariables()) {
        entry.variable.dispose();
      }
    }
    if (this.optimizer) {
      this.optimizer.dispose();
    }
  }

  private invalidateGoalCache(): void {
    if (this.cachedGoalLatent) {
      this.cachedGoalLatent.dispose();
      this.cachedGoalLatent = null;
    }
    this.cachedGoalObsRef = null;
    this.cachedGoalWeightsVersion = -1;
  }

  private rebuildEnergyGridTensor(): void {
    if (this.energyGridActionsTensor) {
      this.energyGridActionsTensor.dispose();
      this.energyGridActionsTensor = null;
    }
    const { xMin, xMax, zMin, zMax, yHeight, gridSize, ikToNormalizedJoints } = this.gridConfig;
    const mapper = ikToNormalizedJoints ?? defaultSO101NormalizedIK;
    const coords: Array<{ x: number; z: number }> = [];
    const actionsFlat = new Float32Array(gridSize * gridSize * JOINT_COUNT);
    let offset = 0;

    for (let zi = 0; zi < gridSize; zi++) {
      const z = gridSize > 1 ? zMin + ((zMax - zMin) * zi) / (gridSize - 1) : 0.5 * (zMin + zMax);
      for (let xi = 0; xi < gridSize; xi++) {
        const x = gridSize > 1 ? xMin + ((xMax - xMin) * xi) / (gridSize - 1) : 0.5 * (xMin + xMax);
        coords.push({ x: Number(x.toFixed(4)), z: Number(z.toFixed(4)) });
        const joints = mapper(x, yHeight, z);
        for (let j = 0; j < JOINT_COUNT; j++) {
          actionsFlat[offset++] = clamp(joints[j] ?? 0, -1, 1);
        }
      }
    }

    this.energyGridCoords = coords;
    this.energyGridActionsTensor = tf.tensor2d(actionsFlat, [coords.length, JOINT_COUNT]);
  }

  private visualStemForward(img: tf.Tensor4D, enc: EncoderWeights): tf.Tensor2D {
    const c1 = tf.leakyRelu(
      tf.add(tf.conv2d(img, enc.conv1W as tf.Tensor4D, 2, 'same'), enc.conv1B),
      0.1
    ) as tf.Tensor4D;
    const c2 = tf.leakyRelu(
      tf.add(tf.conv2d(c1, enc.conv2W as tf.Tensor4D, 2, 'same'), enc.conv2B),
      0.1
    ) as tf.Tensor4D;
    const c3 = tf.leakyRelu(
      tf.add(tf.conv2d(c2, enc.conv3W as tf.Tensor4D, 2, 'same'), enc.conv3B),
      0.1
    ) as tf.Tensor4D;

    const batchSize = img.shape[0];
    const flat12 = tf.transpose(tf.reshape(c2, [batchSize, SPATIAL12_CELLS, CONV2_CHANNELS]), [0, 2, 1]);
    const spatialWeights12 = tf.softmax(flat12, -1);
    const ex12 = tf.sum(tf.mul(spatialWeights12, this.grid12X), 2);
    const ey12 = tf.sum(tf.mul(spatialWeights12, this.grid12Y), 2);

    const flat6 = tf.transpose(tf.reshape(c3, [batchSize, SPATIAL_CELLS, CONV3_CHANNELS]), [0, 2, 1]);
    const spatialWeights6 = tf.softmax(flat6, -1);
    const ex6 = tf.sum(tf.mul(spatialWeights6, this.gridX), 2);
    const ey6 = tf.sum(tf.mul(spatialWeights6, this.gridY), 2);
    const avg6 = tf.mean(flat6, 2);
    return tf.concat([ex12, ey12, ex6, ey6, avg6], 1) as tf.Tensor2D;
  }

  private encodeH(
    overhead: tf.Tensor4D,
    wrist: tf.Tensor4D,
    state: tf.Tensor2D,
    enc: EncoderWeights
  ): tf.Tensor2D {
    const b = overhead.shape[0];
    const stackedImgs = tf.concat([overhead, wrist], 0) as tf.Tensor4D;
    const visAll = this.visualStemForward(stackedImgs, enc);
    const [vOver, vWrist] = tf.split(visAll, [b, b], 0) as [tf.Tensor2D, tf.Tensor2D];
    const p1 = tf.leakyRelu(tf.add(tf.matMul(state, enc.prop1W as tf.Tensor2D), enc.prop1B), 0.1);
    const p2 = tf.leakyRelu(tf.add(tf.matMul(p1, enc.prop2W as tf.Tensor2D), enc.prop2B), 0.1);
    const fused = tf.concat([vOver, vWrist, p2], 1);
    const f1 = tf.leakyRelu(tf.add(tf.matMul(fused, enc.fus1W as tf.Tensor2D), enc.fus1B), 0.1);
    return tf.add(tf.matMul(f1, enc.fus2W as tf.Tensor2D), enc.fus2B) as tf.Tensor2D;
  }

  private projectPreBn(h: tf.Tensor2D, proj: ProjectorWeights): tf.Tensor2D {
    const p1 = tf.leakyRelu(tf.add(tf.matMul(h, proj.proj1W as tf.Tensor2D), proj.proj1B), 0.1);
    return tf.add(tf.matMul(p1, proj.proj2W as tf.Tensor2D), proj.proj2B) as tf.Tensor2D;
  }

  private projectZ(
    h: tf.Tensor2D,
    proj: ProjectorWeights,
    isTraining: boolean,
    statsSink?: StepLossScalars
  ): tf.Tensor2D {
    const preBn = this.projectPreBn(h, proj);
    if (isTraining && preBn.shape[0] > 1) {
      const batchMean = tf.mean(preBn, 0) as tf.Tensor1D;
      const batchVar = tf.mean(tf.square(tf.sub(preBn, batchMean)), 0) as tf.Tensor1D;
      if (statsSink && !statsSink.batchMean) {
        statsSink.batchMean = tf.keep(batchMean.clone());
        statsSink.batchVar = tf.keep(batchVar.clone());
      }
      const norm = tf.div(tf.sub(preBn, batchMean), tf.sqrt(tf.add(batchVar, 1e-5)));
      return tf.add(tf.mul(norm, proj.bnGamma), proj.bnBeta) as tf.Tensor2D;
    }
    const norm = tf.div(
      tf.sub(preBn, proj.bnRunningMean),
      tf.sqrt(tf.add(proj.bnRunningVar, 1e-5))
    );
    return tf.add(tf.mul(norm, proj.bnGamma), proj.bnBeta) as tf.Tensor2D;
  }

  private predictNextLatent(z: tf.Tensor2D, action: tf.Tensor2D): tf.Tensor2D {
    const inp = tf.concat([z, action], 1);
    const h1Pre = tf.add(tf.matMul(inp, this.predictor.fwd1W as tf.Tensor2D), this.predictor.fwd1B) as tf.Tensor2D;
    const h1 = tf.leakyRelu(applyLayerNorm(h1Pre, this.predictor.fwdLnGamma, this.predictor.fwdLnBeta), 0.1);
    const h2 = tf.leakyRelu(tf.add(tf.matMul(h1, this.predictor.fwd2W as tf.Tensor2D), this.predictor.fwd2B), 0.1);
    const delta = tf.add(tf.matMul(h2, this.predictor.fwd3W as tf.Tensor2D), this.predictor.fwd3B);
    return tf.add(z, delta) as tf.Tensor2D;
  }

  private intactActionChunk(z: tf.Tensor2D, intent: tf.Tensor2D, prevAction: tf.Tensor2D): tf.Tensor3D {
    const bilinear = tf.mul(tf.tanh(tf.mul(z, 0.5)), tf.tanh(tf.mul(intent, 0.5)));
    const scaledPrev = tf.mul(prevAction, 0.18);
    const inp = tf.concat([z, intent, bilinear, scaledPrev], 1);
    const h1Pre = tf.add(tf.matMul(inp, this.intact.act1W as tf.Tensor2D), this.intact.act1B) as tf.Tensor2D;
    const h1 = tf.leakyRelu(applyLayerNorm(h1Pre, this.intact.actLnGamma, this.intact.actLnBeta), 0.1);
    const h2 = tf.leakyRelu(tf.add(tf.matMul(h1, this.intact.act2W as tf.Tensor2D), this.intact.act2B), 0.1);
    const raw = tf.add(tf.matMul(h2, this.intact.act3W as tf.Tensor2D), this.intact.act3B);
    const scaled = tf.mul(tf.tanh(raw), 1.04);
    return tf.reshape(scaled, [z.shape[0], ACTION_CHUNK_SIZE, JOINT_COUNT]) as tf.Tensor3D;
  }

  private decodeOverheadLowRes(z: tf.Tensor2D): tf.Tensor4D {
    const detached = stopGradient(z);
    const h1 = tf.leakyRelu(
      tf.add(tf.matMul(detached, this.decoder.dec1W as tf.Tensor2D), this.decoder.dec1B),
      0.1
    );
    const raw = tf.sigmoid(tf.add(tf.matMul(h1, this.decoder.dec2W as tf.Tensor2D), this.decoder.dec2B));
    return tf.reshape(raw, [z.shape[0], DECODER_RES, DECODER_RES, 3]) as tf.Tensor4D;
  }

  private decodeOverheadProbeFullRes(z: tf.Tensor2D): tf.Tensor4D {
    const lowRes = this.decodeOverheadLowRes(z);
    return tf.image.resizeBilinear(lowRes, [OBS_SIZE, OBS_SIZE], false) as tf.Tensor4D;
  }

  private decodeJointProbe(z: tf.Tensor2D): tf.Tensor2D {
    const detached = stopGradient(z);
    const h1 = tf.leakyRelu(
      tf.add(tf.matMul(detached, this.jointProbe.jp1W as tf.Tensor2D), this.jointProbe.jp1B),
      0.1
    );
    const raw = tf.add(tf.matMul(h1, this.jointProbe.jp2W as tf.Tensor2D), this.jointProbe.jp2B);
    return tf.mul(tf.tanh(raw), 1.04) as tf.Tensor2D;
  }

  private computeSlicedSigregLoss(z: tf.Tensor2D, corrZ: tf.Tensor2D): tf.Scalar {
    const dirsRaw = tf.randomNormal([LATENT_DIM, 16], 0, 1, 'float32');
    const dirNorms = safeL2Norm(dirsRaw, 0, true);
    const dirs = tf.div(dirsRaw, dirNorms);
    const proj = tf.matMul(z, dirs);

    const meanPen = tf.mean(tf.square(tf.mean(proj, 0)));
    const projMean = tf.mean(proj, 0, true);
    const projVar = tf.mean(tf.square(tf.sub(proj, projMean)), 0);
    const std = tf.sqrt(tf.add(projVar, 1e-4));
    const varPen = tf.add(
      tf.mean(tf.square(tf.relu(tf.sub(1.0, std)))),
      tf.mul(0.2, tf.mean(tf.square(tf.sub(std, 1.0))))
    );

    const tVals = [0.5, 1.0, 1.5, 2.0];
    let epAcc: tf.Tensor = tf.scalar(0);
    for (const t of tVals) {
      const scaled = tf.mul(proj, t);
      const cosMean = tf.mean(tf.cos(scaled), 0);
      const sinMean = tf.mean(tf.sin(scaled), 0);
      const targetCf = Math.exp(-0.5 * t * t);
      const term = tf.mean(tf.add(tf.square(tf.sub(cosMean, targetCf)), tf.square(sinMean)));
      epAcc = tf.add(epAcc, term);
    }
    const epLoss = tf.div(epAcc, tVals.length);
    const covPen = computeOffDiagonalPenalty(corrZ, this.eyeLatent);
    return tf.add(
      tf.add(meanPen, varPen),
      tf.add(tf.mul(0.5, epLoss), tf.mul(0.45, covPen))
    ) as tf.Scalar;
  }

  private computeRegularizerLoss(h: tf.Tensor2D, z: tf.Tensor2D): tf.Scalar {
    const covH = computeCovarianceTensor(h);
    const covZ = computeCovarianceTensor(z);
    const corrZ = computeCorrelationTensor(z);

    if (this.regularizer === 'sadl') {
      const corrH = computeCorrelationTensor(h);
      const prH = tf.div(computeParticipationRatio(covH, this.eyeLatent), LATENT_DIM);
      const prZ = tf.div(computeParticipationRatio(covZ, this.eyeLatent), LATENT_DIM);
      const hMean = tf.mean(h, 0, true);
      const zMean = tf.mean(z, 0, true);
      const stdH = tf.sqrt(tf.add(tf.mean(tf.square(tf.sub(h, hMean)), 0), 1e-4));
      const stdZ = tf.sqrt(tf.add(tf.mean(tf.square(tf.sub(z, zMean)), 0), 1e-4));

      const demandStd = tf.maximum(stopGradient(stdZ), 1.0);
      const dimDeficit = tf.mean(tf.square(tf.relu(tf.sub(demandStd, stdH))));
      const demandSpec = tf.maximum(stopGradient(prZ), 0.45);
      const specDeficit = tf.square(tf.relu(tf.sub(demandSpec, prH)));
      const hCorrDecor = computeOffDiagonalPenalty(corrH, this.eyeLatent);
      const zSigreg = this.computeSlicedSigregLoss(z, corrZ);

      return tf.add(
        tf.add(tf.mul(1.4, dimDeficit), tf.mul(4.5, specDeficit)),
        tf.add(tf.mul(0.65, hCorrDecor), tf.mul(0.45, zSigreg))
      ) as tf.Scalar;
    }

    if (this.regularizer === 'sigreg') {
      const zSigreg = this.computeSlicedSigregLoss(z, corrZ);
      const hShrink = tf.mul(0.085, tf.mean(tf.square(h)));
      const readoutDecay = tf.mul(0.025, tf.mean(tf.square(this.encoder.fus2W)));
      return tf.add(tf.mul(0.95, zSigreg), tf.add(hShrink, readoutDecay)) as tf.Scalar;
    }

    const hShrink = tf.mul(0.52, tf.mean(tf.square(h)));
    const zShrink = tf.mul(0.12, tf.mean(tf.square(z)));
    const fusDecay = tf.mul(0.16, tf.mean(tf.square(this.encoder.fus2W)));
    const projDecay = tf.mul(0.07, tf.mean(tf.square(this.projector.proj1W)));
    return tf.add(tf.add(hShrink, zShrink), tf.add(fusDecay, projDecay)) as tf.Scalar;
  }

  private applyBatchNormStatsUpdate(
    batchMean: tf.Tensor1D,
    batchVar: tf.Tensor1D,
    momentum = BN_MOMENTUM
  ): void {
    tf.tidy(() => {
      const nextMean = tf.add(tf.mul(momentum, this.projector.bnRunningMean), tf.mul(1 - momentum, batchMean));
      const nextVar = tf.add(tf.mul(momentum, this.projector.bnRunningVar), tf.mul(1 - momentum, batchVar));
      this.projector.bnRunningMean.assign(nextMean);
      this.projector.bnRunningVar.assign(nextVar);
    });
  }

  private calibrateExactFrozenBatchNormStats(
    transitions: IndexedTransition[],
    maxSamples = 256
  ): void {
    const indices = this.sampleUniqueIndices(transitions.length, maxSamples);
    const chunkSize = 64;
    const preBnChunks: tf.Tensor2D[] = [];

    try {
      for (let start = 0; start < indices.length; start += chunkSize) {
        const sliceIdx = indices.slice(start, start + chunkSize);
        const batch = this.createBatchTensors(transitions, sliceIdx);
        try {
          const preBn = tf.tidy(() => {
            const h = this.encodeH(batch.obsOver, batch.obsWrist, batch.state, this.encoder);
            return this.projectPreBn(h, this.projector);
          });
          preBnChunks.push(preBn);
        } finally {
          batch.dispose();
        }
      }

      tf.tidy(() => {
        const allPreBn = preBnChunks.length === 1 ? preBnChunks[0] : (tf.concat(preBnChunks, 0) as tf.Tensor2D);
        const mean = tf.mean(allPreBn, 0);
        const variance = tf.maximum(tf.mean(tf.square(tf.sub(allPreBn, mean)), 0), 1e-4);
        this.projector.bnRunningMean.assign(mean);
        this.projector.bnRunningVar.assign(variance);
        this.targetProjector.bnRunningMean.assign(mean);
        this.targetProjector.bnRunningVar.assign(variance);
      });
    } finally {
      for (const t of preBnChunks) {
        t.dispose();
      }
    }
  }

  private getOnlineTargetPairs(includeBnStats = true): Array<[tf.Variable, tf.Variable]> {
    const pairs: Array<[tf.Variable, tf.Variable]> = [
      [this.targetEncoder.conv1W, this.encoder.conv1W],
      [this.targetEncoder.conv1B, this.encoder.conv1B],
      [this.targetEncoder.conv2W, this.encoder.conv2W],
      [this.targetEncoder.conv2B, this.encoder.conv2B],
      [this.targetEncoder.conv3W, this.encoder.conv3W],
      [this.targetEncoder.conv3B, this.encoder.conv3B],
      [this.targetEncoder.prop1W, this.encoder.prop1W],
      [this.targetEncoder.prop1B, this.encoder.prop1B],
      [this.targetEncoder.prop2W, this.encoder.prop2W],
      [this.targetEncoder.prop2B, this.encoder.prop2B],
      [this.targetEncoder.fus1W, this.encoder.fus1W],
      [this.targetEncoder.fus1B, this.encoder.fus1B],
      [this.targetEncoder.fus2W, this.encoder.fus2W],
      [this.targetEncoder.fus2B, this.encoder.fus2B],
      [this.targetProjector.proj1W, this.projector.proj1W],
      [this.targetProjector.proj1B, this.projector.proj1B],
      [this.targetProjector.proj2W, this.projector.proj2W],
      [this.targetProjector.proj2B, this.projector.proj2B],
      [this.targetProjector.bnGamma, this.projector.bnGamma],
      [this.targetProjector.bnBeta, this.projector.bnBeta],
    ];
    if (includeBnStats) {
      pairs.push(
        [this.targetProjector.bnRunningMean, this.projector.bnRunningMean],
        [this.targetProjector.bnRunningVar, this.projector.bnRunningVar]
      );
    }
    return pairs;
  }

  private updateEmaTargetEncoder(updateBnStats = true): void {
    tf.tidy(() => {
      const pairs = this.getOnlineTargetPairs(updateBnStats);
      for (const [targetVar, onlineVar] of pairs) {
        const updated = tf.add(tf.mul(EMA_TAU, targetVar), tf.mul(1 - EMA_TAU, onlineVar));
        targetVar.assign(updated);
      }
    });
  }

  private hardSyncTargetEncoder(): void {
    tf.tidy(() => {
      const pairs = this.getOnlineTargetPairs(true);
      for (const [targetVar, onlineVar] of pairs) {
        targetVar.assign(onlineVar);
      }
    });
  }

  private buildIndexedDataset(episodes: DemoEpisode[]): {
    transitions: IndexedTransition[];
    episodeGoals: EpisodeGoalRecord[];
    samplePool: number[];
  } {
    const usable = episodes.filter((ep) => ep.rating !== 'bad' && ep.steps.length >= 3);
    const transitions: IndexedTransition[] = [];
    const episodeGoals: EpisodeGoalRecord[] = [];
    const samplePool: number[] = [];

    for (const ep of usable) {
      const epIdx = episodeGoals.length;
      const normGoalState = normalizeJoints(ep.goalState);
      episodeGoals.push({
        goalOver: ep.goalObs.overhead,
        goalWrist: ep.goalObs.wrist,
        goalState: normGoalState,
      });

      const weight =
        ep.source === 'human-correction'
          ? 3
          : ep.rating === 'good'
            ? 2
            : 1;
      const n = ep.steps.length;
      const normStates = ep.steps.map((s) => normalizeJoints(s.state));
      const normActions = ep.steps.map((s) => normalizeJoints(s.action));

      for (let i = 0; i < n; i++) {
        const s0 = ep.steps[i];
        const i1 = Math.min(i + 1, n - 1);
        const i2 = Math.min(i + 2, n - 1);
        const s1 = ep.steps[i1];
        const s2 = ep.steps[i2];
        const prevAction = i > 0 ? normActions[i - 1] : normStates[i];
        const actionChunk = new Array<number>(ACTION_CHUNK_FLOATS);
        for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
          const stepAction = normActions[Math.min(i + k, n - 1)];
          for (let j = 0; j < JOINT_COUNT; j++) {
            actionChunk[k * JOINT_COUNT + j] = stepAction[j] ?? 0;
          }
        }
        const idx = transitions.length;
        transitions.push({
          episodeIndex: epIdx,
          obsOver: s0.obs.overhead,
          obsWrist: s0.obs.wrist,
          state: normStates[i],
          nextOver: s1.obs.overhead,
          nextWrist: s1.obs.wrist,
          nextState: normStates[i1],
          next2Over: s2.obs.overhead,
          next2Wrist: s2.obs.wrist,
          next2State: normStates[i2],
          prevAction,
          actionChunk,
        });
        for (let w = 0; w < weight; w++) {
          samplePool.push(idx);
        }
      }
    }
    return { transitions, episodeGoals, samplePool };
  }

  private encodeEpisodeGoals(episodeGoals: EpisodeGoalRecord[]): tf.Tensor2D {
    const n = episodeGoals.length;
    const overBuf = new Float32Array(n * PIXEL_FLOATS);
    const wristBuf = new Float32Array(n * PIXEL_FLOATS);
    const stateBuf = new Float32Array(n * JOINT_COUNT);

    for (let i = 0; i < n; i++) {
      overBuf.set(episodeGoals[i].goalOver, i * PIXEL_FLOATS);
      wristBuf.set(episodeGoals[i].goalWrist, i * PIXEL_FLOATS);
      for (let j = 0; j < JOINT_COUNT; j++) {
        stateBuf[i * JOINT_COUNT + j] = episodeGoals[i].goalState[j] ?? 0;
      }
    }

    return tf.tidy(() => {
      const overT = tf.tensor4d(overBuf, [n, OBS_SIZE, OBS_SIZE, 3]);
      const wristT = tf.tensor4d(wristBuf, [n, OBS_SIZE, OBS_SIZE, 3]);
      const stateT = tf.tensor2d(stateBuf, [n, JOINT_COUNT]);
      const h = this.encodeH(overT, wristT, stateT, this.targetEncoder);
      return this.projectZ(h, this.targetProjector, false);
    });
  }

  private createBatchTensors(
    transitions: IndexedTransition[],
    indices: number[]
  ): {
    episodeIndices: tf.Tensor1D;
    obsOver: tf.Tensor4D;
    obsWrist: tf.Tensor4D;
    state: tf.Tensor2D;
    nextOver: tf.Tensor4D;
    nextWrist: tf.Tensor4D;
    nextState: tf.Tensor2D;
    next2Over: tf.Tensor4D;
    next2Wrist: tf.Tensor4D;
    next2State: tf.Tensor2D;
    prevAction: tf.Tensor2D;
    actionChunk: tf.Tensor3D;
    dispose: () => void;
  } {
    const b = indices.length;
    const epIdxBuf = new Int32Array(b);
    const obsOverBuf = new Float32Array(b * PIXEL_FLOATS);
    const obsWristBuf = new Float32Array(b * PIXEL_FLOATS);
    const stateBuf = new Float32Array(b * JOINT_COUNT);
    const nextOverBuf = new Float32Array(b * PIXEL_FLOATS);
    const nextWristBuf = new Float32Array(b * PIXEL_FLOATS);
    const nextStateBuf = new Float32Array(b * JOINT_COUNT);
    const next2OverBuf = new Float32Array(b * PIXEL_FLOATS);
    const next2WristBuf = new Float32Array(b * PIXEL_FLOATS);
    const next2StateBuf = new Float32Array(b * JOINT_COUNT);
    const prevActionBuf = new Float32Array(b * JOINT_COUNT);
    const actionChunkBuf = new Float32Array(b * ACTION_CHUNK_FLOATS);

    for (let i = 0; i < b; i++) {
      const tr = transitions[indices[i]];
      epIdxBuf[i] = tr.episodeIndex;
      const imgOff = i * PIXEL_FLOATS;
      const jOff = i * JOINT_COUNT;
      const cOff = i * ACTION_CHUNK_FLOATS;

      obsOverBuf.set(tr.obsOver, imgOff);
      obsWristBuf.set(tr.obsWrist, imgOff);
      nextOverBuf.set(tr.nextOver, imgOff);
      nextWristBuf.set(tr.nextWrist, imgOff);
      next2OverBuf.set(tr.next2Over, imgOff);
      next2WristBuf.set(tr.next2Wrist, imgOff);

      for (let j = 0; j < JOINT_COUNT; j++) {
        stateBuf[jOff + j] = tr.state[j] ?? 0;
        nextStateBuf[jOff + j] = tr.nextState[j] ?? 0;
        next2StateBuf[jOff + j] = tr.next2State[j] ?? 0;
        prevActionBuf[jOff + j] = tr.prevAction[j] ?? 0;
      }
      for (let k = 0; k < ACTION_CHUNK_FLOATS; k++) {
        actionChunkBuf[cOff + k] = tr.actionChunk[k];
      }
    }

    const episodeIndices = tf.tensor1d(epIdxBuf, 'int32');
    const obsOver = tf.tensor4d(obsOverBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const obsWrist = tf.tensor4d(obsWristBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const state = tf.tensor2d(stateBuf, [b, JOINT_COUNT]);
    const nextOver = tf.tensor4d(nextOverBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const nextWrist = tf.tensor4d(nextWristBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const nextState = tf.tensor2d(nextStateBuf, [b, JOINT_COUNT]);
    const next2Over = tf.tensor4d(next2OverBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const next2Wrist = tf.tensor4d(next2WristBuf, [b, OBS_SIZE, OBS_SIZE, 3]);
    const next2State = tf.tensor2d(next2StateBuf, [b, JOINT_COUNT]);
    const prevAction = tf.tensor2d(prevActionBuf, [b, JOINT_COUNT]);
    const actionChunk = tf.tensor3d(actionChunkBuf, [b, ACTION_CHUNK_SIZE, JOINT_COUNT]);

    return {
      episodeIndices,
      obsOver,
      obsWrist,
      state,
      nextOver,
      nextWrist,
      nextState,
      next2Over,
      next2Wrist,
      next2State,
      prevAction,
      actionChunk,
      dispose: () => {
        episodeIndices.dispose();
        obsOver.dispose();
        obsWrist.dispose();
        state.dispose();
        nextOver.dispose();
        nextWrist.dispose();
        nextState.dispose();
        next2Over.dispose();
        next2Wrist.dispose();
        next2State.dispose();
        prevAction.dispose();
        actionChunk.dispose();
      },
    };
  }

  private precomputeFrozenStage2Tables(
    transitions: IndexedTransition[],
    episodeGoals: EpisodeGoalRecord[]
  ): FrozenStage2Tables {
    const n = transitions.length;
    const chunkSize = 64;
    const zChunks: tf.Tensor2D[] = [];
    const zNextChunks: tf.Tensor2D[] = [];
    const zNext2Chunks: tf.Tensor2D[] = [];
    const lowResChunks: tf.Tensor4D[] = [];

    const epIdxBuf = new Int32Array(n);
    const stateBuf = new Float32Array(n * JOINT_COUNT);
    const prevBuf = new Float32Array(n * JOINT_COUNT);
    const chunkBuf = new Float32Array(n * ACTION_CHUNK_FLOATS);

    for (let i = 0; i < n; i++) {
      const tr = transitions[i];
      epIdxBuf[i] = tr.episodeIndex;
      for (let j = 0; j < JOINT_COUNT; j++) {
        stateBuf[i * JOINT_COUNT + j] = tr.state[j] ?? 0;
        prevBuf[i * JOINT_COUNT + j] = tr.prevAction[j] ?? 0;
      }
      for (let k = 0; k < ACTION_CHUNK_FLOATS; k++) {
        chunkBuf[i * ACTION_CHUNK_FLOATS + k] = tr.actionChunk[k];
      }
    }

    const zGoalAll = this.encodeEpisodeGoals(episodeGoals);

    try {
      for (let start = 0; start < n; start += chunkSize) {
        const end = Math.min(n, start + chunkSize);
        const indices = new Array<number>(end - start);
        for (let i = 0; i < indices.length; i++) {
          indices[i] = start + i;
        }
        const batch = this.createBatchTensors(transitions, indices);
        try {
          const encoded = tf.tidy(() => {
            const b = batch.obsOver.shape[0];
            const allOver = tf.concat([batch.obsOver, batch.nextOver, batch.next2Over], 0) as tf.Tensor4D;
            const allWrist = tf.concat([batch.obsWrist, batch.nextWrist, batch.next2Wrist], 0) as tf.Tensor4D;
            const allState = tf.concat([batch.state, batch.nextState, batch.next2State], 0) as tf.Tensor2D;
            const hAll = this.encodeH(allOver, allWrist, allState, this.encoder);
            const zAllLocal = this.projectZ(hAll, this.projector, false);
            const [z0, z1, z2] = tf.split(zAllLocal, [b, b, b], 0) as [tf.Tensor2D, tf.Tensor2D, tf.Tensor2D];
            const lowRes = tf.avgPool(batch.obsOver, 3, 3, 'valid') as tf.Tensor4D;
            return { z0, z1, z2, lowRes };
          });
          zChunks.push(encoded.z0);
          zNextChunks.push(encoded.z1);
          zNext2Chunks.push(encoded.z2);
          lowResChunks.push(encoded.lowRes);
        } finally {
          batch.dispose();
        }
      }

      const zAll = zChunks.length === 1 ? zChunks[0].clone() : (tf.concat(zChunks, 0) as tf.Tensor2D);
      const zNextAll = zNextChunks.length === 1 ? zNextChunks[0].clone() : (tf.concat(zNextChunks, 0) as tf.Tensor2D);
      const zNext2All = zNext2Chunks.length === 1 ? zNext2Chunks[0].clone() : (tf.concat(zNext2Chunks, 0) as tf.Tensor2D);
      const lowResOverAll =
        lowResChunks.length === 1 ? lowResChunks[0].clone() : (tf.concat(lowResChunks, 0) as tf.Tensor4D);
      const epIndexAll = tf.tensor1d(epIdxBuf, 'int32');
      const stateAll = tf.tensor2d(stateBuf, [n, JOINT_COUNT]);
      const prevActionAll = tf.tensor2d(prevBuf, [n, JOINT_COUNT]);
      const actionChunkAll = tf.tensor3d(chunkBuf, [n, ACTION_CHUNK_SIZE, JOINT_COUNT]);

      return {
        zAll,
        zNextAll,
        zNext2All,
        zGoalAll,
        epIndexAll,
        stateAll,
        prevActionAll,
        actionChunkAll,
        lowResOverAll,
        dispose: () => {
          zAll.dispose();
          zNextAll.dispose();
          zNext2All.dispose();
          zGoalAll.dispose();
          epIndexAll.dispose();
          stateAll.dispose();
          prevActionAll.dispose();
          actionChunkAll.dispose();
          lowResOverAll.dispose();
        },
      };
    } catch (error) {
      zGoalAll.dispose();
      throw error;
    } finally {
      for (const t of zChunks) t.dispose();
      for (const t of zNextChunks) t.dispose();
      for (const t of zNext2Chunks) t.dispose();
      for (const t of lowResChunks) t.dispose();
    }
  }

  private sampleBatchIndices(pool: number[], batchSize: number): number[] {
    const out = new Array<number>(batchSize);
    for (let i = 0; i < batchSize; i++) {
      out[i] = pool[Math.floor(Math.random() * pool.length)];
    }
    return out;
  }

  private sampleUniqueIndices(total: number, count: number): number[] {
    const n = Math.min(total, count);
    const out = new Array<number>(n);
    if (n >= total) {
      for (let i = 0; i < n; i++) {
        out[i] = i;
      }
      return out;
    }
    const stride = total / n;
    const offset = Math.random() * stride;
    for (let i = 0; i < n; i++) {
      out[i] = Math.min(total - 1, Math.floor(offset + i * stride));
    }
    return out;
  }

  private async evaluateRepresentationStats(transitions: IndexedTransition[]): Promise<RepresentationStats> {
    const diagCount = Math.min(128, Math.max(16, transitions.length));
    const diagIndices = this.sampleUniqueIndices(transitions.length, diagCount);
    const batch = this.createBatchTensors(transitions, diagIndices);

    let covHData: Float32Array | Int32Array | Uint8Array;
    let covZData: Float32Array | Int32Array | Uint8Array;
    let prHVal = 1;
    let prZVal = 1;

    try {
      const diagTensors = tf.tidy(() => {
        const h = this.encodeH(batch.obsOver, batch.obsWrist, batch.state, this.encoder);
        const z = this.projectZ(h, this.projector, false);
        const covH = computeCovarianceTensor(h);
        const covZ = computeCovarianceTensor(z);
        const prH = computeParticipationRatio(covH, this.eyeLatent);
        const prZ = computeParticipationRatio(covZ, this.eyeLatent);
        return { covH, covZ, prH, prZ };
      });
      try {
        const [cH, cZ, pH, pZ] = await Promise.all([
          diagTensors.covH.data(),
          diagTensors.covZ.data(),
          diagTensors.prH.data(),
          diagTensors.prZ.data(),
        ]);
        covHData = cH;
        covZData = cZ;
        prHVal = pH[0];
        prZVal = pZ[0];
      } finally {
        diagTensors.covH.dispose();
        diagTensors.covZ.dispose();
        diagTensors.prH.dispose();
        diagTensors.prZ.dispose();
      }
    } finally {
      batch.dispose();
    }

    const encoderRank = computeEffectiveRankFromSymmetricCovariance(covHData, LATENT_DIM);
    const projectorRank = computeEffectiveRankFromSymmetricCovariance(covZData, LATENT_DIM);
    const encoderSupply = clamp(prHVal / LATENT_DIM, 0, 1);
    const projectorDemand = clamp(Math.max(prZVal / LATENT_DIM, 0.45), 0, 1);
    const sadlDeficit = Math.max(0, projectorDemand - encoderSupply);

    return {
      encoderRank: Number(encoderRank.toFixed(2)),
      projectorRank: Number(projectorRank.toFixed(2)),
      encoderSupply: Number(encoderSupply.toFixed(4)),
      projectorDemand: Number(projectorDemand.toFixed(4)),
      sadlDeficit: Number(sadlDeficit.toFixed(4)),
      collapseWarning: encoderRank < 10.0,
    };
  }

  public async train(episodes: DemoEpisode[], options: TrainOptions = {}): Promise<EpochMetrics[]> {
    if (this.disposed) {
      throw new Error('Cannot train a disposed IntactJepaEngine.');
    }
    await this.init();

    const { transitions, episodeGoals, samplePool } = this.buildIndexedDataset(episodes);
    if (transitions.length < 4 || samplePool.length === 0 || episodeGoals.length === 0) {
      return this.metricsHistory.slice();
    }

    if (options.fresh) {
      this.reset(this.regularizer);
    }
    this.invalidateGoalCache();

    const epochs = options.epochs ?? 52;
    const batchSize = Math.min(options.batchSize ?? 40, Math.max(12, transitions.length));
    const yieldEvery = options.yieldEveryEpochs ?? 1;
    const stage1Ratio = options.fresh === false ? 0.55 : 0.68;
    const stage1Epochs = Math.max(1, Math.min(epochs - 1, Math.floor(epochs * stage1Ratio)));
    const stage2Epochs = Math.max(0, epochs - stage1Epochs);
    const stage1StepsPerEpoch = 4;
    const stage2StepsPerEpoch = 10;
    const baseLr = options.learningRate ?? 0.0028;

    this.setOptimizerLearningRate(this.optimizer, baseLr);

    const allTrainableVars = this.getTrainableVariables();
    const stage2HeadVars = this.getStage2HeadVariables();
    const startEpoch = this.metricsHistory.length;

    let stage1Completed = false;

    for (let ep = 1; ep <= stage1Epochs; ep++) {
      if (options.signal?.aborted) {
        break;
      }

      const progress = ep / epochs;
      let accTotal = 0;
      let accFwd = 0;
      let accLocal = 0;
      let accGoal = 0;
      let accReg = 0;

      const epochGoalLatents = this.encodeEpisodeGoals(episodeGoals);

      try {
        for (let step = 0; step < stage1StepsPerEpoch; step++) {
          const indices = this.sampleBatchIndices(samplePool, batchSize);
          const batch = this.createBatchTensors(transitions, indices);

          try {
            const targets = tf.tidy(() => {
              const b = batch.obsOver.shape[0];
              const tgtOver = tf.concat([batch.nextOver, batch.next2Over], 0) as tf.Tensor4D;
              const tgtWrist = tf.concat([batch.nextWrist, batch.next2Wrist], 0) as tf.Tensor4D;
              const tgtState = tf.concat([batch.nextState, batch.next2State], 0) as tf.Tensor2D;
              const hTgtAll = this.encodeH(tgtOver, tgtWrist, tgtState, this.targetEncoder);
              const zTgtAll = this.projectZ(hTgtAll, this.targetProjector, false);
              const [zNextTgt, zNext2Tgt] = tf.split(zTgtAll, [b, b], 0) as [tf.Tensor2D, tf.Tensor2D];
              const zGoalTgt = tf.gather(epochGoalLatents, batch.episodeIndices) as tf.Tensor2D;
              const lowResOverTarget = tf.avgPool(batch.obsOver, 3, 3, 'valid') as tf.Tensor4D;
              return { zNextTgt, zNext2Tgt, zGoalTgt, lowResOverTarget };
            });

            try {
              const stepScalars: StepLossScalars = {};

              const gradResult = tf.variableGrads(() => {
                const b = batch.obsOver.shape[0];
                const allOver = tf.concat([batch.obsOver, batch.nextOver], 0) as tf.Tensor4D;
                const allWrist = tf.concat([batch.obsWrist, batch.nextWrist], 0) as tf.Tensor4D;
                const allState = tf.concat([batch.state, batch.nextState], 0) as tf.Tensor2D;

                const hAll = this.encodeH(allOver, allWrist, allState, this.encoder);
                const [hT, hNext] = tf.split(hAll, [b, b], 0) as [tf.Tensor2D, tf.Tensor2D];
                const zT = this.projectZ(hT, this.projector, true, stepScalars);
                const zNext = this.projectZ(hNext, this.projector, true);

                const a0 = tf.squeeze(tf.slice(batch.actionChunk, [0, 0, 0], [-1, 1, -1]), [1]) as tf.Tensor2D;
                const a1 = tf.squeeze(tf.slice(batch.actionChunk, [0, 1, 0], [-1, 1, -1]), [1]) as tf.Tensor2D;
                const zPred1 = this.predictNextLatent(zT, a0);
                const zPred2 = this.predictNextLatent(zPred1, a1);

                const fwdLoss1 = tf.losses.meanSquaredError(targets.zNextTgt, zPred1);
                const fwdLoss2 = tf.losses.meanSquaredError(targets.zNext2Tgt, zPred2);
                const fwdLoss = tf.add(fwdLoss1, tf.mul(0.7, fwdLoss2)) as tf.Scalar;

                const prevNoise = tf.randomNormal(batch.prevAction.shape, 0, 0.08, 'float32');
                const dropMask = tf.cast(tf.greater(tf.randomUniform([b, 1]), 0.65), 'float32');
                const noisyPrev = tf.mul(tf.add(batch.prevAction, prevNoise), dropMask) as tf.Tensor2D;

                const zPolicy = this.regularizer === 'vanilla' ? stopGradient(zT) : zT;
                const localIntent = tf.sub(zNext, zT) as tf.Tensor2D;
                const goalIntent = tf.sub(stopGradient(targets.zGoalTgt), zPolicy) as tf.Tensor2D;

                const predLocal = this.intactActionChunk(zPolicy, localIntent, noisyPrev);
                const predGoal = this.intactActionChunk(zPolicy, goalIntent, noisyPrev);

                const localErr = tf.mul(tf.square(tf.sub(predLocal, batch.actionChunk)), this.chunkJointWeights);
                const goalErr = tf.mul(tf.square(tf.sub(predGoal, batch.actionChunk)), this.chunkJointWeights);
                const localActionLoss = tf.mean(localErr) as tf.Scalar;
                const goalActionLoss = tf.mean(goalErr) as tf.Scalar;

                const regLoss = this.computeRegularizerLoss(hT, zT);

                const reconLow = this.decodeOverheadLowRes(zT);
                const decLoss = tf.losses.meanSquaredError(targets.lowResOverTarget, reconLow);
                const probeLoss = tf.losses.meanSquaredError(batch.state, this.decodeJointProbe(zT));

                const fwdWeight = this.regularizer === 'vanilla' ? 1.8 : 0.9;
                const localWeight = this.regularizer === 'vanilla' ? 0.6 : 1.7;
                const goalWeight = this.regularizer === 'vanilla' ? 1.0 : 4.2;

                const total = tf.add(
                  tf.add(tf.mul(fwdWeight, fwdLoss), tf.mul(localWeight, localActionLoss)),
                  tf.add(
                    tf.add(tf.mul(goalWeight, goalActionLoss), regLoss),
                    tf.add(tf.mul(0.45, decLoss), tf.mul(0.45, probeLoss))
                  )
                ) as tf.Scalar;

                stepScalars.fwd = tf.keep(fwdLoss.clone());
                stepScalars.local = tf.keep(localActionLoss.clone());
                stepScalars.goal = tf.keep(goalActionLoss.clone());
                stepScalars.reg = tf.keep(regLoss.clone());

                return total;
              }, allTrainableVars);

              try {
                const clippedList: Array<{ name: string; tensor: tf.Tensor }> = [];
                tf.tidy(() => {
                  for (const [name, g] of Object.entries(gradResult.grads)) {
                    clippedList.push({
                      name,
                      tensor: tf.keep(tf.clipByValue(g, -2.5, 2.5)),
                    });
                  }
                });
                try {
                  this.optimizer.applyGradients(clippedList);
                } finally {
                  for (const item of clippedList) {
                    item.tensor.dispose();
                  }
                }

                if (stepScalars.batchMean && stepScalars.batchVar) {
                  const bnMomentum = startEpoch === 0 && ep <= 3 ? 0.5 : BN_MOMENTUM;
                  this.applyBatchNormStatsUpdate(stepScalars.batchMean, stepScalars.batchVar, bnMomentum);
                }
                this.updateEmaTargetEncoder(true);

                const [totArr, fwdArr, locArr, golArr, regArr] = await Promise.all([
                  gradResult.value.data(),
                  stepScalars.fwd ? stepScalars.fwd.data() : Promise.resolve(new Float32Array([0])),
                  stepScalars.local ? stepScalars.local.data() : Promise.resolve(new Float32Array([0])),
                  stepScalars.goal ? stepScalars.goal.data() : Promise.resolve(new Float32Array([0])),
                  stepScalars.reg ? stepScalars.reg.data() : Promise.resolve(new Float32Array([0])),
                ]);
                accTotal += totArr[0];
                accFwd += fwdArr[0];
                accLocal += locArr[0];
                accGoal += golArr[0];
                accReg += regArr[0];
              } finally {
                gradResult.value.dispose();
                for (const g of Object.values(gradResult.grads)) {
                  g.dispose();
                }
                stepScalars.fwd?.dispose();
                stepScalars.local?.dispose();
                stepScalars.goal?.dispose();
                stepScalars.reg?.dispose();
                stepScalars.batchMean?.dispose();
                stepScalars.batchVar?.dispose();
              }
            } finally {
              targets.zNextTgt.dispose();
              targets.zNext2Tgt.dispose();
              targets.zGoalTgt.dispose();
              targets.lowResOverTarget.dispose();
            }
          } finally {
            batch.dispose();
          }
        }
      } finally {
        epochGoalLatents.dispose();
      }

      const repStats = await this.evaluateRepresentationStats(transitions);
      const epochMetrics: EpochMetrics = {
        epoch: startEpoch + ep,
        totalLoss: Number((accTotal / stage1StepsPerEpoch).toFixed(4)),
        fwdLoss: Number((accFwd / stage1StepsPerEpoch).toFixed(4)),
        localActionLoss: Number((accLocal / stage1StepsPerEpoch).toFixed(4)),
        goalActionLoss: Number((accGoal / stage1StepsPerEpoch).toFixed(4)),
        regLoss: Number((accReg / stage1StepsPerEpoch).toFixed(4)),
        ...repStats,
      };

      this.metricsHistory.push(epochMetrics);
      this.weightsVersion += 1;
      options.onEpoch?.(epochMetrics, progress);

      if (ep % yieldEvery === 0) {
        await yieldToEventLoop();
      }
      if (ep === stage1Epochs) {
        stage1Completed = true;
      }
    }

    if (stage1Completed && !options.signal?.aborted) {
      this.calibrateExactFrozenBatchNormStats(transitions, 256);
      this.hardSyncTargetEncoder();

      if (stage2Epochs > 0) {
        const frozenStats = await this.evaluateRepresentationStats(transitions);
        const lastRegLoss = this.metricsHistory[this.metricsHistory.length - 1]?.regLoss ?? 0;
        const tables = this.precomputeFrozenStage2Tables(transitions, episodeGoals);
        const stage2Optimizer = tf.train.adam(0.0032);
        const s2MaxLr = 0.0032;
        const s2MinLr = 0.0003;

        try {
          for (let s2Ep = 1; s2Ep <= stage2Epochs; s2Ep++) {
            if (options.signal?.aborted) {
              break;
            }

            const globalEp = stage1Epochs + s2Ep;
            const progress = globalEp / epochs;
            const decayFrac = (s2Ep - 1) / Math.max(1, stage2Epochs - 1);
            const cosine = 0.5 * (1 + Math.cos(Math.PI * decayFrac));
            this.setOptimizerLearningRate(stage2Optimizer, s2MinLr + (s2MaxLr - s2MinLr) * cosine);

            let accTotal = 0;
            let accFwd = 0;
            let accLocal = 0;
            let accGoal = 0;

            for (let step = 0; step < stage2StepsPerEpoch; step++) {
              const indices = this.sampleBatchIndices(samplePool, batchSize);
              const idxTensor = tf.tensor1d(indices, 'int32');

              try {
                const stepScalars: StepLossScalars = {};

                const gradResult = tf.variableGrads(() => {
                  const zT = tf.gather(tables.zAll, idxTensor) as tf.Tensor2D;
                  const zNext = tf.gather(tables.zNextAll, idxTensor) as tf.Tensor2D;
                  const zNext2 = tf.gather(tables.zNext2All, idxTensor) as tf.Tensor2D;
                  const epIdx = tf.gather(tables.epIndexAll, idxTensor) as tf.Tensor1D;
                  const zGoal = tf.gather(tables.zGoalAll, epIdx) as tf.Tensor2D;
                  const state = tf.gather(tables.stateAll, idxTensor) as tf.Tensor2D;
                  const prevAction = tf.gather(tables.prevActionAll, idxTensor) as tf.Tensor2D;
                  const actionChunk = tf.gather(tables.actionChunkAll, idxTensor) as tf.Tensor3D;
                  const lowResOver = tf.gather(tables.lowResOverAll, idxTensor) as tf.Tensor4D;

                  const b = zT.shape[0];
                  const zNoisy = tf.add(zT, tf.randomNormal(zT.shape, 0, 0.04, 'float32')) as tf.Tensor2D;

                  const a0 = tf.squeeze(tf.slice(actionChunk, [0, 0, 0], [-1, 1, -1]), [1]) as tf.Tensor2D;
                  const a1 = tf.squeeze(tf.slice(actionChunk, [0, 1, 0], [-1, 1, -1]), [1]) as tf.Tensor2D;
                  const zPred1 = this.predictNextLatent(zNoisy, a0);
                  const zPred2 = this.predictNextLatent(zPred1, a1);

                  const fwdLoss1 = tf.losses.meanSquaredError(zNext, zPred1);
                  const fwdLoss2 = tf.losses.meanSquaredError(zNext2, zPred2);
                  const fwdLoss = tf.add(fwdLoss1, tf.mul(0.7, fwdLoss2)) as tf.Scalar;

                  const prevNoise = tf.randomNormal(prevAction.shape, 0, 0.08, 'float32');
                  const dropMask = tf.cast(tf.greater(tf.randomUniform([b, 1]), 0.65), 'float32');
                  const noisyPrev = tf.mul(tf.add(prevAction, prevNoise), dropMask) as tf.Tensor2D;

                  const localIntent = tf.sub(zNext, zNoisy) as tf.Tensor2D;
                  const goalIntent = tf.sub(zGoal, zNoisy) as tf.Tensor2D;

                  const predLocal = this.intactActionChunk(zNoisy, localIntent, noisyPrev);
                  const predGoal = this.intactActionChunk(zNoisy, goalIntent, noisyPrev);

                  const localErr = tf.mul(tf.square(tf.sub(predLocal, actionChunk)), this.chunkJointWeights);
                  const goalErr = tf.mul(tf.square(tf.sub(predGoal, actionChunk)), this.chunkJointWeights);
                  const localActionLoss = tf.mean(localErr) as tf.Scalar;
                  const goalActionLoss = tf.mean(goalErr) as tf.Scalar;

                  const reconLow = this.decodeOverheadLowRes(zT);
                  const decLoss = tf.losses.meanSquaredError(lowResOver, reconLow);
                  const probeLoss = tf.losses.meanSquaredError(state, this.decodeJointProbe(zT));

                  const total = tf.add(
                    tf.add(tf.mul(1.2, fwdLoss), tf.mul(0.6, localActionLoss)),
                    tf.add(tf.mul(6.0, goalActionLoss), tf.add(tf.mul(0.5, decLoss), tf.mul(0.5, probeLoss)))
                  ) as tf.Scalar;

                  stepScalars.fwd = tf.keep(fwdLoss.clone());
                  stepScalars.local = tf.keep(localActionLoss.clone());
                  stepScalars.goal = tf.keep(goalActionLoss.clone());

                  return total;
                }, stage2HeadVars);

                try {
                  const clippedList: Array<{ name: string; tensor: tf.Tensor }> = [];
                  tf.tidy(() => {
                    for (const [name, g] of Object.entries(gradResult.grads)) {
                      clippedList.push({
                        name,
                        tensor: tf.keep(tf.clipByValue(g, -2.5, 2.5)),
                      });
                    }
                  });
                  try {
                    stage2Optimizer.applyGradients(clippedList);
                  } finally {
                    for (const item of clippedList) {
                      item.tensor.dispose();
                    }
                  }

                  const [totArr, fwdArr, locArr, golArr] = await Promise.all([
                    gradResult.value.data(),
                    stepScalars.fwd ? stepScalars.fwd.data() : Promise.resolve(new Float32Array([0])),
                    stepScalars.local ? stepScalars.local.data() : Promise.resolve(new Float32Array([0])),
                    stepScalars.goal ? stepScalars.goal.data() : Promise.resolve(new Float32Array([0])),
                  ]);
                  accTotal += totArr[0];
                  accFwd += fwdArr[0];
                  accLocal += locArr[0];
                  accGoal += golArr[0];
                } finally {
                  gradResult.value.dispose();
                  for (const g of Object.values(gradResult.grads)) {
                    g.dispose();
                  }
                  stepScalars.fwd?.dispose();
                  stepScalars.local?.dispose();
                  stepScalars.goal?.dispose();
                }
              } finally {
                idxTensor.dispose();
              }
            }

            const epochMetrics: EpochMetrics = {
              epoch: startEpoch + globalEp,
              totalLoss: Number((accTotal / stage2StepsPerEpoch).toFixed(4)),
              fwdLoss: Number((accFwd / stage2StepsPerEpoch).toFixed(4)),
              localActionLoss: Number((accLocal / stage2StepsPerEpoch).toFixed(4)),
              goalActionLoss: Number((accGoal / stage2StepsPerEpoch).toFixed(4)),
              regLoss: lastRegLoss,
              ...frozenStats,
            };

            this.metricsHistory.push(epochMetrics);
            this.weightsVersion += 1;
            options.onEpoch?.(epochMetrics, progress);

            if (s2Ep % yieldEvery === 0) {
              await yieldToEventLoop();
            }
          }
        } finally {
          stage2Optimizer.dispose();
          tables.dispose();
        }
      }
    }

    this.invalidateGoalCache();
    this.setOptimizerLearningRate(this.optimizer, baseLr);
    this.trained = true;
    this.weightsVersion += 1;
    return this.metricsHistory.slice();
  }

  private getOrComputeGoalLatent(goalObs: DualCameraObservation, normGoalState: number[]): tf.Tensor2D {
    if (
      this.cachedGoalLatent &&
      this.cachedGoalObsRef === goalObs &&
      this.cachedGoalWeightsVersion === this.weightsVersion
    ) {
      return this.cachedGoalLatent;
    }
    this.invalidateGoalCache();
    const latent = tf.tidy(() => {
      const gOver = tf.tensor4d(goalObs.overhead, [1, OBS_SIZE, OBS_SIZE, 3]);
      const gWrist = tf.tensor4d(goalObs.wrist, [1, OBS_SIZE, OBS_SIZE, 3]);
      const gState = tf.tensor2d(normGoalState, [1, JOINT_COUNT]);
      const hGoal = this.encodeH(gOver, gWrist, gState, this.targetEncoder);
      return this.projectZ(hGoal, this.targetProjector, false);
    });
    this.cachedGoalObsRef = goalObs;
    this.cachedGoalLatent = latent;
    this.cachedGoalWeightsVersion = this.weightsVersion;
    return latent;
  }

  private runCemSearch(
    zT: tf.Tensor2D,
    zG: tf.Tensor2D,
    normStateVec: number[]
  ): {
    bestChunk: tf.Tensor3D;
    eliteSequences: tf.Tensor3D;
  } {
    const numSamples = 32;
    const numElites = 6;
    const iterations = 3;

    const baseState = new Float32Array(ACTION_CHUNK_SIZE * JOINT_COUNT);
    for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
      for (let j = 0; j < JOINT_COUNT; j++) {
        baseState[k * JOINT_COUNT + j] = clamp(normStateVec[j] ?? 0, -1, 1);
      }
    }

    let mean = tf.tensor2d(baseState, [ACTION_CHUNK_SIZE, JOINT_COUNT]);
    let std = tf.fill([ACTION_CHUNK_SIZE, JOINT_COUNT], 0.36, 'float32') as tf.Tensor2D;
    let elites = tf.tile(tf.expandDims(mean, 0), [numElites, 1, 1]) as tf.Tensor3D;

    try {
      const zTiled = tf.tile(zT, [numSamples, 1]) as tf.Tensor2D;
      const zGTiled = tf.tile(zG, [numSamples, 1]) as tf.Tensor2D;

      try {
        for (let iter = 0; iter < iterations; iter++) {
          const nextStats = tf.tidy(() => {
            const noise = tf.randomNormal([numSamples, ACTION_CHUNK_SIZE, JOINT_COUNT], 0, 1, 'float32');
            const rawSamples = tf.add(
              tf.expandDims(mean, 0),
              tf.mul(noise, tf.expandDims(std, 0))
            );
            const samples = tf.clipByValue(rawSamples, -1, 1) as tf.Tensor3D;

            let zRoll: tf.Tensor2D = zTiled;
            let totalCost: tf.Tensor1D = tf.zeros([numSamples], 'float32');

            for (let stepIdx = 0; stepIdx < ACTION_CHUNK_SIZE; stepIdx++) {
              const stepAction = tf.squeeze(
                tf.slice(samples, [0, stepIdx, 0], [numSamples, 1, JOINT_COUNT]),
                [1]
              ) as tf.Tensor2D;
              zRoll = this.predictNextLatent(zRoll, stepAction);
              const dist = safeL2Norm(tf.sub(zRoll, zGTiled), 1) as tf.Tensor1D;
              const weight = stepIdx === ACTION_CHUNK_SIZE - 1 ? 1.0 : 0.3;
              totalCost = tf.add(totalCost, tf.mul(weight, dist)) as tf.Tensor1D;
            }

            const negCost = tf.neg(totalCost);
            const top = tf.topk(negCost, numElites, true);
            const eliteSeqs = tf.gather(samples, top.indices) as tf.Tensor3D;
            const nextMean = tf.mean(eliteSeqs, 0) as tf.Tensor2D;
            const nextVar = tf.mean(tf.square(tf.sub(eliteSeqs, tf.expandDims(nextMean, 0))), 0);
            const nextStd = tf.maximum(tf.sqrt(tf.add(nextVar, 1e-4)), 0.05) as tf.Tensor2D;
            return { eliteSeqs, nextMean, nextStd };
          });

          mean.dispose();
          std.dispose();
          elites.dispose();
          mean = nextStats.nextMean;
          std = nextStats.nextStd;
          elites = nextStats.eliteSeqs;
        }
      } finally {
        zTiled.dispose();
        zGTiled.dispose();
      }

      const bestChunk = tf.expandDims(mean, 0) as tf.Tensor3D;
      const eliteOut = elites.clone() as tf.Tensor3D;
      return { bestChunk, eliteSequences: eliteOut };
    } finally {
      mean.dispose();
      std.dispose();
      elites.dispose();
    }
  }

  public async predictStep(options: PredictOptions): Promise<PolicyStepResult> {
    if (this.disposed) {
      throw new Error('Cannot run predictStep on a disposed IntactJepaEngine.');
    }
    await this.init();

    const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
    const controlMode: ControlMode = options.controlMode ?? 'intact';
    const includeEnergyGrid = options.includeEnergyGrid ?? true;
    const includeImagined = options.includeImagined ?? true;

    const normState = normalizeJoints(options.state);
    const normGoalState = normalizeJoints(options.goalState);
    const normPrevAction = normalizeJoints(options.prevAction ?? options.state);

    const zG = this.getOrComputeGoalLatent(options.goalObs, normGoalState);

    let stepOut!: PredictOutputTensors;
    tf.tidy(() => {
      const obsOver = tf.tensor4d(options.obs.overhead, [1, OBS_SIZE, OBS_SIZE, 3]);
      const obsWrist = tf.tensor4d(options.obs.wrist, [1, OBS_SIZE, OBS_SIZE, 3]);
      const stateTensor = tf.tensor2d(normState, [1, JOINT_COUNT]);
      const prevTensor = tf.tensor2d(normPrevAction, [1, JOINT_COUNT]);

      const hT = this.encodeH(obsOver, obsWrist, stateTensor, this.encoder);
      const zT = this.projectZ(hT, this.projector, false);
      const latentDistTensor = safeL2Norm(tf.sub(zG, zT), 1) as tf.Tensor1D;

      let chunkTensor: tf.Tensor3D;
      let cemElitesTensor: tf.Tensor3D | null = null;

      if (controlMode === 'cem') {
        const cem = this.runCemSearch(zT, zG, normState);
        chunkTensor = cem.bestChunk;
        cemElitesTensor = cem.eliteSequences;
      } else {
        const intent = tf.sub(zG, zT) as tf.Tensor2D;
        chunkTensor = tf.clipByValue(this.intactActionChunk(zT, intent, prevTensor), -1, 1) as tf.Tensor3D;
      }

      const futureJointTensors: tf.Tensor2D[] = [];
      let zRoll: tf.Tensor2D = zT;
      let zNext1: tf.Tensor2D = zT;

      for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
        const aStep = tf.squeeze(tf.slice(chunkTensor, [0, k, 0], [1, 1, JOINT_COUNT]), [1]) as tf.Tensor2D;
        zRoll = this.predictNextLatent(zRoll, aStep);
        if (k === 0) {
          zNext1 = zRoll;
        }
        const probeJoints = tf.clipByValue(this.decodeJointProbe(zRoll), -1, 1) as tf.Tensor2D;
        const blended = tf.add(tf.mul(0.7, aStep), tf.mul(0.3, probeJoints)) as tf.Tensor2D;
        futureJointTensors.push(blended);
      }

      const futureJointsStacked = tf.concat(futureJointTensors, 0) as tf.Tensor2D;
      const imaginedTensor = includeImagined
        ? (tf.reshape(this.decodeOverheadProbeFullRes(zNext1), [PIXEL_FLOATS]) as tf.Tensor1D)
        : null;

      let energyTensor: tf.Tensor1D | null = null;
      if (includeEnergyGrid && this.energyGridActionsTensor) {
        const nGrid = this.energyGridCoords.length;
        const zTiled = tf.tile(zT, [nGrid, 1]) as tf.Tensor2D;
        const zGTiled = tf.tile(zG, [nGrid, 1]) as tf.Tensor2D;
        const qTiled = tf.tile(stateTensor, [nGrid, 1]) as tf.Tensor2D;
        const a1 = tf.add(tf.mul(0.5, qTiled), tf.mul(0.5, this.energyGridActionsTensor)) as tf.Tensor2D;
        const zG1 = this.predictNextLatent(zTiled, a1);
        const zG2 = this.predictNextLatent(zG1, this.energyGridActionsTensor);
        energyTensor = safeL2Norm(tf.sub(zG2, zGTiled), 1) as tf.Tensor1D;
      }

      stepOut = {
        chunkTensor: tf.keep(chunkTensor),
        futureJointsStacked: tf.keep(futureJointsStacked),
        latentDistTensor: tf.keep(latentDistTensor),
        imaginedTensor: imaginedTensor ? tf.keep(imaginedTensor) : null,
        cemElitesTensor: cemElitesTensor ? tf.keep(cemElitesTensor) : null,
        energyTensor: energyTensor ? tf.keep(energyTensor) : null,
      };
    });

    try {
      const [chunkData, futureData, distData, imaginedData, cemData, energyData] = await Promise.all([
        stepOut.chunkTensor.data(),
        stepOut.futureJointsStacked.data(),
        stepOut.latentDistTensor.data(),
        stepOut.imaginedTensor ? stepOut.imaginedTensor.data() : Promise.resolve(null),
        stepOut.cemElitesTensor ? stepOut.cemElitesTensor.data() : Promise.resolve(null),
        stepOut.energyTensor ? stepOut.energyTensor.data() : Promise.resolve(null),
      ]);

      const actionChunk: number[][] = [];
      const predictedFutureJoints: number[][] = [];

      for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
        const normChunkRow = new Array<number>(JOINT_COUNT);
        const normFutureRow = new Array<number>(JOINT_COUNT);
        for (let j = 0; j < JOINT_COUNT; j++) {
          normChunkRow[j] = clamp(chunkData[k * JOINT_COUNT + j], -1, 1);
          normFutureRow[j] = clamp(futureData[k * JOINT_COUNT + j], -1, 1);
        }
        actionChunk.push(denormalizeJoints(normChunkRow));
        predictedFutureJoints.push(denormalizeJoints(normFutureRow));
      }

      const imaginedOverhead = imaginedData
        ? new Float32Array(imaginedData)
        : new Float32Array(PIXEL_FLOATS);

      let cemCandidateSequences: number[][][] | undefined;
      if (cemData) {
        const eliteCount = 6;
        cemCandidateSequences = [];
        let cursor = 0;
        for (let e = 0; e < eliteCount; e++) {
          const seq: number[][] = [];
          for (let k = 0; k < ACTION_CHUNK_SIZE; k++) {
            const normRow = new Array<number>(JOINT_COUNT);
            for (let j = 0; j < JOINT_COUNT; j++) {
              normRow[j] = clamp(cemData[cursor++], -1, 1);
            }
            seq.push(denormalizeJoints(normRow));
          }
          cemCandidateSequences.push(seq);
        }
      }

      let energyGrid: EnergyGridSample[] | undefined;
      if (energyData) {
        energyGrid = this.energyGridCoords.map((coord, idx) => ({
          x: coord.x,
          z: coord.z,
          energy: Number(energyData[idx].toFixed(4)),
        }));
      }

      const latencyMs = Number(
        ((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0).toFixed(2)
      );

      return {
        action: actionChunk[0],
        actionChunk,
        predictedFutureJoints,
        latencyMs,
        latentDistance: Number(distData[0].toFixed(4)),
        imaginedOverhead,
        cemCandidateSequences,
        energyGrid,
      };
    } finally {
      stepOut.chunkTensor.dispose();
      stepOut.futureJointsStacked.dispose();
      stepOut.latentDistTensor.dispose();
      stepOut.imaginedTensor?.dispose();
      stepOut.cemElitesTensor?.dispose();
      stepOut.energyTensor?.dispose();
    }
  }

  public async exportWeights(): Promise<IntactJepaWeightsBundle> {
    const named = this.getAllNamedVariables();
    const tensors: SerializedTensorWeight[] = [];
    for (const entry of named) {
      const data = await entry.variable.data();
      const values = new Array<number>(data.length);
      for (let i = 0; i < data.length; i++) {
        values[i] = Number(data[i].toFixed(6));
      }
      tensors.push({
        name: entry.key,
        shape: entry.variable.shape.slice(),
        values,
      });
    }
    return {
      architecture: 'intact-jepa-sadl-v1',
      obsSize: OBS_SIZE,
      latentDim: LATENT_DIM,
      actionChunkSize: ACTION_CHUNK_SIZE,
      jointCount: JOINT_COUNT,
      regularizer: this.regularizer,
      backend: activeBackendName,
      exportedAt: new Date().toISOString(),
      tensors,
    };
  }

  public async importWeights(bundle: IntactJepaWeightsBundle): Promise<void> {
    if (bundle.architecture !== 'intact-jepa-sadl-v1') {
      throw new Error(`Unsupported weight bundle architecture: ${bundle.architecture}`);
    }
    this.regularizer = bundle.regularizer;
    const byKey = new Map<string, tf.Variable>();
    for (const entry of this.getAllNamedVariables()) {
      byKey.set(entry.key, entry.variable);
    }
    tf.tidy(() => {
      for (const spec of bundle.tensors) {
        const variable = byKey.get(spec.name);
        if (!variable) {
          continue;
        }
        const tensor = tf.tensor(spec.values, spec.shape, 'float32');
        variable.assign(tensor);
      }
    });
    this.invalidateGoalCache();
    this.trained = true;
    this.weightsVersion += 1;
  }

  public dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.invalidateGoalCache();
    this.disposeWeights();
    this.grid12X.dispose();
    this.grid12Y.dispose();
    this.gridX.dispose();
    this.gridY.dispose();
    this.eyeLatent.dispose();
    this.chunkJointWeights.dispose();
    if (this.energyGridActionsTensor) {
      this.energyGridActionsTensor.dispose();
      this.energyGridActionsTensor = null;
    }
  }
}
