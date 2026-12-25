import {
  ArenaStatePayload,
  DaggerDoneEvent,
  DaggerProgressEvent,
  DaggerRequest,
  EngineHealth,
  PolicyLoadRequest,
  PolicyLoadResponse,
  PolicyStepRequest,
  PolicyStepResponse,
  SceneGoalRequest,
  SceneInitRequest,
  SceneObjectRequest,
  SceneResetRequest,
  TaskKind,
  TrainDoneEvent,
  TrainEpochEvent,
  TrainStageEvent,
  TrainStartRequest,
} from './contracts';

const DEFAULT_ENGINE_URL = ['http:', '', '127.0.0.1:8765'].join('/');

export class EngineClientError extends Error {
  status: number;

  constructor(message: string, status = 0) {
    super(message);
    this.name = 'EngineClientError';
    this.status = status;
  }
}

export interface TrainStreamHandlers {
  onStage?: (event: TrainStageEvent) => void;
  onEpoch?: (event: TrainEpochEvent) => void;
  onDone?: (event: TrainDoneEvent) => void;
  onError?: (message: string) => void;
}

export interface DaggerStreamHandlers {
  onProgress?: (event: DaggerProgressEvent) => void;
  onDone?: (event: DaggerDoneEvent) => void;
  onError?: (message: string) => void;
}

export function getEngineBaseUrl(): string {
  const configured =
    typeof process !== 'undefined' ? process.env.NEXT_PUBLIC_ENGINE_URL : undefined;
  const raw = configured && configured.trim().length > 0 ? configured.trim() : DEFAULT_ENGINE_URL;
  return raw.endsWith('/') ? raw.slice(0, -1) : raw;
}

async function readErrorText(response: Response): Promise<string> {
  try {
    const text = await response.text();
    if (!text) {
      return `HTTP ${response.status}`;
    }
    try {
      const parsed = JSON.parse(text) as Record<string, unknown>;
      if (typeof parsed.detail === 'string') {
        return parsed.detail;
      }
      if (typeof parsed.error === 'string') {
        return parsed.error;
      }
      if (typeof parsed.message === 'string') {
        return parsed.message;
      }
    } catch {
      return text.slice(0, 240);
    }
    return text.slice(0, 240);
  } catch {
    return `HTTP ${response.status}`;
  }
}

interface RawSseMessage {
  event: string;
  data: string;
}

function parseSseBlock(block: string): RawSseMessage | null {
  const lines = block.split(/\r?\n/);
  let eventName = 'message';
  const dataLines: string[] = [];

  for (const line of lines) {
    if (!line || line.startsWith(':')) {
      continue;
    }
    const colonIdx = line.indexOf(':');
    const field = colonIdx === -1 ? line : line.slice(0, colonIdx);
    let value = colonIdx === -1 ? '' : line.slice(colonIdx + 1);
    if (value.startsWith(' ')) {
      value = value.slice(1);
    }
    if (field === 'event') {
      eventName = value;
    } else if (field === 'data') {
      dataLines.push(value);
    }
  }

  if (dataLines.length === 0) {
    return null;
  }
  return {
    event: eventName,
    data: dataLines.join('\n'),
  };
}

async function consumeSseStream(
  response: Response,
  onMessage: (eventName: string, payload: unknown) => void
): Promise<void> {
  if (!response.body) {
    throw new EngineClientError('Streaming response body unavailable', response.status);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  const flushBlocks = (finalFlush: boolean): void => {
    const normalized = buffer.replace(/\r\n/g, '\n');
    const parts = normalized.split('\n\n');
    const remainder = finalFlush ? '' : (parts.pop() ?? '');
    buffer = remainder;

    for (const part of parts) {
      const trimmed = part.trim();
      if (!trimmed) {
        continue;
      }
      const parsedBlock = parseSseBlock(trimmed);
      if (!parsedBlock) {
        continue;
      }
      let payload: unknown = parsedBlock.data;
      try {
        payload = JSON.parse(parsedBlock.data);
      } catch {
        payload = parsedBlock.data;
      }
      onMessage(parsedBlock.event, payload);
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        flushBlocks(true);
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      flushBlocks(false);
    }
  } finally {
    reader.releaseLock();
  }
}

export class EngineClient {
  private baseUrl: string;

  constructor(baseUrl?: string) {
    const raw = baseUrl && baseUrl.trim().length > 0 ? baseUrl.trim() : getEngineBaseUrl();
    this.baseUrl = raw.endsWith('/') ? raw.slice(0, -1) : raw;
  }

  getBaseUrl(): string {
    return this.baseUrl;
  }

  private async requestJson<T>(
    path: string,
    init?: RequestInit
  ): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: {
        'Content-Type': 'application/json',
        ...(init?.headers ?? {}),
      },
    });
    if (!response.ok) {
      const detail = await readErrorText(response);
      throw new EngineClientError(detail, response.status);
    }
    return (await response.json()) as T;
  }

  async getHealth(signal?: AbortSignal): Promise<EngineHealth> {
    const response = await fetch(`${this.baseUrl}/health`, {
      method: 'GET',
      cache: 'no-store',
      signal,
    });
    if (!response.ok) {
      const detail = await readErrorText(response);
      throw new EngineClientError(detail, response.status);
    }
    return (await response.json()) as EngineHealth;
  }

  async initScene(
    req: SceneInitRequest,
    signal?: AbortSignal
  ): Promise<{ state: ArenaStatePayload }> {
    return this.requestJson<{ state: ArenaStatePayload }>('/scene/init', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async resetScene(
    req: SceneResetRequest = {},
    signal?: AbortSignal
  ): Promise<{ state: ArenaStatePayload }> {
    return this.requestJson<{ state: ArenaStatePayload }>('/scene/reset', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async setGoal(
    req: SceneGoalRequest,
    signal?: AbortSignal
  ): Promise<{ state: ArenaStatePayload }> {
    return this.requestJson<{ state: ArenaStatePayload }>('/scene/goal', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async updateObject(
    req: SceneObjectRequest,
    signal?: AbortSignal
  ): Promise<{ state: ArenaStatePayload }> {
    return this.requestJson<{ state: ArenaStatePayload }>('/scene/object', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async loadPolicy(
    req: PolicyLoadRequest,
    signal?: AbortSignal
  ): Promise<PolicyLoadResponse> {
    return this.requestJson<PolicyLoadResponse>('/policy/load', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async stepPolicy(
    req: PolicyStepRequest,
    signal?: AbortSignal
  ): Promise<PolicyStepResponse> {
    return this.requestJson<PolicyStepResponse>('/policy/step', {
      method: 'POST',
      body: JSON.stringify(req),
      signal,
    });
  }

  async stopTraining(): Promise<{ stopped: boolean }> {
    return this.requestJson<{ stopped: boolean }>('/train/stop', {
      method: 'POST',
      body: JSON.stringify({}),
    });
  }

  getLeRobotExportUrl(taskKind: TaskKind): string {
    return `${this.baseUrl}/export/lerobot?taskKind=${encodeURIComponent(taskKind)}`;
  }

  async exportLeRobotBundle(
    taskKind: TaskKind,
    signal?: AbortSignal
  ): Promise<Record<string, unknown>> {
    const response = await fetch(this.getLeRobotExportUrl(taskKind), {
      method: 'GET',
      cache: 'no-store',
      signal,
    });
    if (!response.ok) {
      const detail = await readErrorText(response);
      throw new EngineClientError(detail, response.status);
    }
    return (await response.json()) as Record<string, unknown>;
  }

  async streamTrain(
    req: TrainStartRequest,
    handlers: TrainStreamHandlers = {},
    signal?: AbortSignal
  ): Promise<TrainDoneEvent | null> {
    const response = await fetch(`${this.baseUrl}/train/start`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(req),
      signal,
    });
    if (!response.ok) {
      const detail = await readErrorText(response);
      throw new EngineClientError(detail, response.status);
    }

    let donePayload: TrainDoneEvent | null = null;
    await consumeSseStream(response, (eventName, payload) => {
      if (eventName === 'error') {
        const msg =
          typeof payload === 'string'
            ? payload
            : typeof (payload as Record<string, unknown>)?.message === 'string'
              ? String((payload as Record<string, unknown>).message)
              : 'Training stream error';
        handlers.onError?.(msg);
        return;
      }
      if (!payload || typeof payload !== 'object') {
        return;
      }
      const obj = payload as Record<string, unknown>;
      if (eventName === 'stage' || (eventName === 'message' && 'stage' in obj && !('metrics' in obj))) {
        handlers.onStage?.(obj as unknown as TrainStageEvent);
      } else if (
        eventName === 'epoch' ||
        (eventName === 'message' && 'epoch' in obj && 'metrics' in obj)
      ) {
        handlers.onEpoch?.(obj as unknown as TrainEpochEvent);
      } else if (eventName === 'done' || (eventName === 'message' && ('primarySummary' in obj || 'stopped' in obj))) {
        donePayload = obj as unknown as TrainDoneEvent;
        handlers.onDone?.(donePayload);
      }
    });
    return donePayload;
  }

  async streamDagger(
    req: DaggerRequest = {},
    handlers: DaggerStreamHandlers = {},
    signal?: AbortSignal
  ): Promise<DaggerDoneEvent | null> {
    const response = await fetch(`${this.baseUrl}/policy/dagger`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(req),
      signal,
    });
    if (!response.ok) {
      const detail = await readErrorText(response);
      throw new EngineClientError(detail, response.status);
    }

    let donePayload: DaggerDoneEvent | null = null;
    await consumeSseStream(response, (eventName, payload) => {
      if (eventName === 'error') {
        const msg =
          typeof payload === 'string'
            ? payload
            : typeof (payload as Record<string, unknown>)?.message === 'string'
              ? String((payload as Record<string, unknown>).message)
              : 'DAgger stream error';
        handlers.onError?.(msg);
        return;
      }
      if (!payload || typeof payload !== 'object') {
        return;
      }
      const obj = payload as Record<string, unknown>;
      if (
        eventName === 'progress' ||
        (eventName === 'message' && 'message' in obj && !('recovered' in obj) && !('summary' in obj))
      ) {
        handlers.onProgress?.(obj as unknown as DaggerProgressEvent);
      } else if (
        eventName === 'done' ||
        (eventName === 'message' && ('recovered' in obj || 'summary' in obj || 'state' in obj))
      ) {
        donePayload = obj as unknown as DaggerDoneEvent;
        handlers.onDone?.(donePayload);
      }
    });
    return donePayload;
  }
}

export const engineClient = new EngineClient();
