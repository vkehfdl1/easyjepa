import {
  ACTION_CHUNK_SIZE,
  DemoEpisode,
  EpochMetrics,
  JOINT_COUNT,
  LATENT_DIM,
  OBS_SIZE,
  RegularizerMode,
  SceneSpec,
} from '@/lib/contracts';

export const SO101_JOINT_NAMES = [
  'shoulder_pan',
  'shoulder_lift',
  'elbow_flex',
  'wrist_flex',
  'wrist_roll',
  'gripper',
] as const;

export const SO101_JOINT_LIMITS_RAD: ReadonlyArray<readonly [number, number]> = [
  [-1.92, 1.92],
  [-1.745, 1.745],
  [-1.69, 1.69],
  [-1.658, 1.658],
  [-2.74, 2.84],
  [-0.174, 1.745],
];

export const SO101_SERVO_IDS = [1, 2, 3, 4, 5, 6] as const;
export const SO101_BAUD_RATE = 1000000;

const STS_CENTER_TICK = 2048;
const STS_MAX_TICK = 4095;
const STS_TICKS_PER_RAD = 4096 / (2 * Math.PI);
const STS_BROADCAST_ID = 0xfe;
const STS_INST_WRITE = 0x03;
const STS_INST_SYNC_WRITE = 0x83;
const STS_REG_TORQUE_ENABLE = 0x28;
const STS_REG_GOAL_POSITION = 0x2a;

interface WebSerialPortInfo {
  usbVendorId?: number;
  usbProductId?: number;
}

interface WebSerialPortLike {
  open(options: { baudRate: number; dataBits?: number; stopBits?: number; parity?: 'none' | 'even' | 'odd' }): Promise<void>;
  close(): Promise<void>;
  getInfo?: () => WebSerialPortInfo;
  writable: WritableStream<Uint8Array> | null;
  readable: ReadableStream<Uint8Array> | null;
}

interface WebSerialLike {
  requestPort(options?: { filters?: Array<{ usbVendorId?: number; usbProductId?: number }> }): Promise<WebSerialPortLike>;
}

interface NavigatorWithSerial extends Navigator {
  serial?: WebSerialLike;
}

export interface HardwareBridgeStatus {
  supported: boolean;
  connected: boolean;
  emergencyStopped: boolean;
  baudRate: number;
  packetsSent: number;
  lastPacketAt: number | null;
  lastError: string | null;
  portInfo: WebSerialPortInfo | null;
}

export interface SerializedTensorWeight {
  name: string;
  shape: number[];
  values: number[];
}

export interface IntactJepaWeightsBundle {
  architecture: 'intact-jepa-sadl-v1';
  obsSize: number;
  latentDim: number;
  actionChunkSize: number;
  jointCount: number;
  regularizer: RegularizerMode;
  backend: string;
  exportedAt: string;
  tensors: SerializedTensorWeight[];
}

export interface LeRobotExportParams {
  scene: SceneSpec;
  episodes: DemoEpisode[];
  metrics: EpochMetrics[];
  regularizer: RegularizerMode;
  weights?: IntactJepaWeightsBundle | null;
  fps?: number;
  includeObservations?: boolean;
}

export interface LeRobotExportEpisode {
  episode_index: number;
  id: string;
  task: string;
  goal_text: string;
  source: DemoEpisode['source'];
  rating: DemoEpisode['rating'];
  success: boolean;
  length: number;
  created_at: number;
  states: number[][];
  actions: number[][];
  goal_state: number[];
  observation_digest: {
    overhead_mean_rgb: [number, number, number];
    wrist_mean_rgb: [number, number, number];
  };
  quantized_overhead_u8?: number[][];
  quantized_wrist_u8?: number[][];
}

export interface LeRobotExportPackage {
  format: 'lerobot-so101-intact-jepa-v1';
  created_at: string;
  robot: {
    type: 'so101_follower';
    dof: number;
    actuator: 'feetech_sts3215';
    baud_rate: number;
    servo_ids: readonly number[];
    joint_names: readonly string[];
    joint_limits_rad: ReadonlyArray<readonly [number, number]>;
  };
  info: {
    codebase_version: 'v2.1';
    fps: number;
    total_episodes: number;
    total_frames: number;
    successful_episodes: number;
    features: {
      'observation.images.overhead': { dtype: 'float32'; shape: [number, number, number] };
      'observation.images.wrist': { dtype: 'float32'; shape: [number, number, number] };
      'observation.state': { dtype: 'float32'; shape: [number]; names: readonly string[] };
      action: { dtype: 'float32'; shape: [number]; names: readonly string[] };
    };
  };
  scene: SceneSpec;
  training: {
    regularizer: RegularizerMode;
    latent_dim: number;
    action_chunk_size: number;
    epochs_completed: number;
    final_metrics: EpochMetrics | null;
    history: EpochMetrics[];
  };
  episodes: LeRobotExportEpisode[];
  model_weights: IntactJepaWeightsBundle | null;
}

function clampValue(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}

function computeStsChecksum(bytes: Uint8Array, startIndex: number, endExclusive: number): number {
  let sum = 0;
  for (let i = startIndex; i < endExclusive; i++) {
    sum += bytes[i];
  }
  return (~sum) & 0xff;
}

export function radiansToStsTicks(rad: number, jointIndex: number): number {
  const limits = SO101_JOINT_LIMITS_RAD[jointIndex] ?? [-Math.PI, Math.PI];
  const clamped = clampValue(rad, limits[0], limits[1]);
  const raw = Math.round(STS_CENTER_TICK + clamped * STS_TICKS_PER_RAD);
  return clampValue(raw, 0, STS_MAX_TICK);
}

export function stsTicksToRadians(ticks: number, jointIndex: number): number {
  const clampedTicks = clampValue(ticks, 0, STS_MAX_TICK);
  const rad = (clampedTicks - STS_CENTER_TICK) / STS_TICKS_PER_RAD;
  const limits = SO101_JOINT_LIMITS_RAD[jointIndex] ?? [-Math.PI, Math.PI];
  return clampValue(rad, limits[0], limits[1]);
}

export class WebSerialSO101Bridge {
  private port: WebSerialPortLike | null = null;
  private writer: WritableStreamDefaultWriter<Uint8Array> | null = null;
  private emergencyStopped = false;
  private baudRate = SO101_BAUD_RATE;
  private packetsSent = 0;
  private lastPacketAt: number | null = null;
  private lastError: string | null = null;
  private portInfo: WebSerialPortInfo | null = null;
  private writeQueue: Promise<void> = Promise.resolve();

  public static isSupported(): boolean {
    if (typeof navigator === 'undefined') {
      return false;
    }
    return Boolean((navigator as NavigatorWithSerial).serial);
  }

  public isConnected(): boolean {
    return this.port !== null && this.writer !== null;
  }

  public isEmergencyStopped(): boolean {
    return this.emergencyStopped;
  }

  public getStatus(): HardwareBridgeStatus {
    return {
      supported: WebSerialSO101Bridge.isSupported(),
      connected: this.isConnected(),
      emergencyStopped: this.emergencyStopped,
      baudRate: this.baudRate,
      packetsSent: this.packetsSent,
      lastPacketAt: this.lastPacketAt,
      lastError: this.lastError,
      portInfo: this.portInfo,
    };
  }

  public async connect(baudRate = SO101_BAUD_RATE): Promise<HardwareBridgeStatus> {
    if (!WebSerialSO101Bridge.isSupported()) {
      this.lastError = 'WebSerial API is unavailable in this browser. Use Chrome or Edge over localhost/HTTPS.';
      throw new Error(this.lastError);
    }

    if (this.isConnected()) {
      await this.disconnect();
    }

    const serial = (navigator as NavigatorWithSerial).serial;
    if (!serial) {
      this.lastError = 'WebSerial API unavailable.';
      throw new Error(this.lastError);
    }

    try {
      const port = await serial.requestPort();
      await port.open({
        baudRate,
        dataBits: 8,
        stopBits: 1,
        parity: 'none',
      });

      if (!port.writable) {
        await port.close();
        throw new Error('Selected serial port has no writable stream.');
      }

      this.port = port;
      this.writer = port.writable.getWriter();
      this.baudRate = baudRate;
      this.emergencyStopped = false;
      this.lastError = null;
      this.portInfo = port.getInfo ? port.getInfo() : null;

      await this.setTorqueEnabled(true);
      return this.getStatus();
    } catch (error) {
      this.lastError = error instanceof Error ? error.message : String(error);
      await this.disconnect();
      throw error;
    }
  }

  public async disconnect(): Promise<void> {
    if (this.writer) {
      try {
        await this.writer.close();
      } catch {
      }
      try {
        this.writer.releaseLock();
      } catch {
      }
      this.writer = null;
    }

    if (this.port) {
      try {
        await this.port.close();
      } catch {
      }
      this.port = null;
    }
    this.portInfo = null;
  }

  public buildTorquePacket(servoId: number, enabled: boolean): Uint8Array {
    const packet = new Uint8Array(8);
    packet[0] = 0xff;
    packet[1] = 0xff;
    packet[2] = servoId & 0xff;
    packet[3] = 4;
    packet[4] = STS_INST_WRITE;
    packet[5] = STS_REG_TORQUE_ENABLE;
    packet[6] = enabled ? 1 : 0;
    packet[7] = computeStsChecksum(packet, 2, 7);
    return packet;
  }

  public buildSyncWritePacket(
    jointsRad: number[],
    speedTicks = 1200,
    moveTimeMs = 0
  ): Uint8Array {
    const dataLengthPerServo = 6;
    const servoCount = SO101_SERVO_IDS.length;
    const payloadLength = 4 + servoCount * (1 + dataLengthPerServo);
    const packet = new Uint8Array(4 + payloadLength);

    packet[0] = 0xff;
    packet[1] = 0xff;
    packet[2] = STS_BROADCAST_ID;
    packet[3] = payloadLength;
    packet[4] = STS_INST_SYNC_WRITE;
    packet[5] = STS_REG_GOAL_POSITION;
    packet[6] = dataLengthPerServo;

    const clampedTime = clampValue(Math.round(moveTimeMs), 0, 30000);
    const clampedSpeed = clampValue(Math.round(speedTicks), 0, 3400);

    let offset = 7;
    for (let i = 0; i < servoCount; i++) {
      const rad = i < jointsRad.length ? jointsRad[i] : 0;
      const ticks = radiansToStsTicks(rad, i);
      packet[offset++] = SO101_SERVO_IDS[i];
      packet[offset++] = ticks & 0xff;
      packet[offset++] = (ticks >> 8) & 0xff;
      packet[offset++] = clampedTime & 0xff;
      packet[offset++] = (clampedTime >> 8) & 0xff;
      packet[offset++] = clampedSpeed & 0xff;
      packet[offset++] = (clampedSpeed >> 8) & 0xff;
    }

    packet[offset] = computeStsChecksum(packet, 2, offset);
    return packet;
  }

  public async setTorqueEnabled(enabled: boolean): Promise<void> {
    const packet = this.buildTorquePacket(STS_BROADCAST_ID, enabled);
    await this.writePacket(packet, true);
  }

  public async sendJointTargets(
    jointsRad: number[],
    speedTicks = 1200,
    moveTimeMs = 0
  ): Promise<void> {
    if (this.emergencyStopped) {
      return;
    }
    if (!this.isConnected()) {
      return;
    }
    const packet = this.buildSyncWritePacket(jointsRad, speedTicks, moveTimeMs);
    await this.writePacket(packet, false);
  }

  public async emergencyStop(): Promise<void> {
    this.emergencyStopped = true;
    this.lastError = 'Emergency Stop engaged: servo torque disabled.';
    if (!this.isConnected()) {
      return;
    }
    const broadcastDisable = this.buildTorquePacket(STS_BROADCAST_ID, false);
    await this.writePacket(broadcastDisable, true);
    for (const servoId of SO101_SERVO_IDS) {
      await this.writePacket(this.buildTorquePacket(servoId, false), true);
    }
  }

  public async clearEmergencyStop(): Promise<void> {
    this.emergencyStopped = false;
    this.lastError = null;
    if (this.isConnected()) {
      await this.setTorqueEnabled(true);
    }
  }

  private async writePacket(packet: Uint8Array, bypassEstop: boolean): Promise<void> {
    if (!bypassEstop && this.emergencyStopped) {
      return;
    }
    const activeWriter = this.writer;
    if (!activeWriter) {
      return;
    }

    const executeWrite = async (): Promise<void> => {
      if (!bypassEstop && this.emergencyStopped) {
        return;
      }
      if (!this.writer) {
        return;
      }
      try {
        await this.writer.write(packet);
        this.packetsSent += 1;
        this.lastPacketAt = Date.now();
      } catch (error) {
        this.lastError = error instanceof Error ? error.message : String(error);
        throw error;
      }
    };

    this.writeQueue = this.writeQueue.then(executeWrite, executeWrite);
    await this.writeQueue;
  }
}

function computeMeanRgb(frame: Float32Array): [number, number, number] {
  const pixelCount = Math.max(1, Math.floor(frame.length / 3));
  let r = 0;
  let g = 0;
  let b = 0;
  for (let i = 0; i < pixelCount * 3; i += 3) {
    r += frame[i];
    g += frame[i + 1];
    b += frame[i + 2];
  }
  return [
    Number((r / pixelCount).toFixed(4)),
    Number((g / pixelCount).toFixed(4)),
    Number((b / pixelCount).toFixed(4)),
  ];
}

function quantizeFrameToU8(frame: Float32Array): number[] {
  const out = new Array<number>(frame.length);
  for (let i = 0; i < frame.length; i++) {
    out[i] = clampValue(Math.round(frame[i] * 255), 0, 255);
  }
  return out;
}

function roundVector(values: number[]): number[] {
  return values.map((v) => Number(v.toFixed(5)));
}

export function buildLeRobotExportPackage(params: LeRobotExportParams): LeRobotExportPackage {
  const fps = params.fps ?? 15;
  const includeObservations = params.includeObservations ?? false;

  const exportedEpisodes: LeRobotExportEpisode[] = params.episodes.map((ep, index) => {
    const firstObs = ep.steps[0]?.obs ?? ep.goalObs;
    const baseEpisode: LeRobotExportEpisode = {
      episode_index: index,
      id: ep.id,
      task: ep.taskName,
      goal_text: ep.goalText,
      source: ep.source,
      rating: ep.rating,
      success: ep.success,
      length: ep.steps.length,
      created_at: ep.createdAt,
      states: ep.steps.map((s) => roundVector(s.state)),
      actions: ep.steps.map((s) => roundVector(s.action)),
      goal_state: roundVector(ep.goalState),
      observation_digest: {
        overhead_mean_rgb: computeMeanRgb(firstObs.overhead),
        wrist_mean_rgb: computeMeanRgb(firstObs.wrist),
      },
    };

    if (includeObservations) {
      baseEpisode.quantized_overhead_u8 = ep.steps.map((s) => quantizeFrameToU8(s.obs.overhead));
      baseEpisode.quantized_wrist_u8 = ep.steps.map((s) => quantizeFrameToU8(s.obs.wrist));
    }

    return baseEpisode;
  });

  const totalFrames = exportedEpisodes.reduce((acc, ep) => acc + ep.length, 0);
  const successfulEpisodes = exportedEpisodes.filter((ep) => ep.success).length;
  const finalMetrics = params.metrics.length > 0 ? params.metrics[params.metrics.length - 1] : null;

  return {
    format: 'lerobot-so101-intact-jepa-v1',
    created_at: new Date().toISOString(),
    robot: {
      type: 'so101_follower',
      dof: JOINT_COUNT,
      actuator: 'feetech_sts3215',
      baud_rate: SO101_BAUD_RATE,
      servo_ids: SO101_SERVO_IDS,
      joint_names: SO101_JOINT_NAMES,
      joint_limits_rad: SO101_JOINT_LIMITS_RAD,
    },
    info: {
      codebase_version: 'v2.1',
      fps,
      total_episodes: exportedEpisodes.length,
      total_frames: totalFrames,
      successful_episodes: successfulEpisodes,
      features: {
        'observation.images.overhead': {
          dtype: 'float32',
          shape: [OBS_SIZE, OBS_SIZE, 3],
        },
        'observation.images.wrist': {
          dtype: 'float32',
          shape: [OBS_SIZE, OBS_SIZE, 3],
        },
        'observation.state': {
          dtype: 'float32',
          shape: [JOINT_COUNT],
          names: SO101_JOINT_NAMES,
        },
        action: {
          dtype: 'float32',
          shape: [JOINT_COUNT],
          names: SO101_JOINT_NAMES,
        },
      },
    },
    scene: params.scene,
    training: {
      regularizer: params.regularizer,
      latent_dim: LATENT_DIM,
      action_chunk_size: ACTION_CHUNK_SIZE,
      epochs_completed: params.metrics.length,
      final_metrics: finalMetrics,
      history: params.metrics,
    },
    episodes: exportedEpisodes,
    model_weights: params.weights ?? null,
  };
}

export function downloadJsonBundle(data: unknown, filename = 'easyjepa-so101-lerobot-bundle.json'): void {
  if (typeof window === 'undefined' || typeof document === 'undefined') {
    return;
  }
  const serialized = JSON.stringify(data, null, 2);
  const blob = new Blob([serialized], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);
  window.setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1500);
}
