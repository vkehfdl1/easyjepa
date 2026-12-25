import {
  GoalZone,
  ObjectShape,
  SceneObjectSpec,
  SceneSpec,
  TaskKind,
  Vec3,
} from '@/lib/contracts';

export interface OptionalLLMConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
}

export interface SceneSynthesisResult {
  spec: SceneSpec;
  mode: 'llm' | 'local';
  note: string;
}

interface ColorEntry {
  key: string;
  label: string;
  hex: string;
  tokens: string[];
}

const COLOR_PALETTE: ColorEntry[] = [
  {
    key: 'red',
    label: 'Red',
    hex: '#ef4444',
    tokens: ['red', 'crimson', 'coral', 'scarlet', '빨간', '빨강', '적색', '붉은', '레드'],
  },
  {
    key: 'blue',
    label: 'Blue',
    hex: '#3b82f6',
    tokens: ['blue', 'cobalt', 'navy', 'indigo', '파란', '파랑', '청색', '푸른', '블루'],
  },
  {
    key: 'green',
    label: 'Green',
    hex: '#10b981',
    tokens: ['green', 'emerald', 'mint', 'lime', '초록', '녹색', '연두', '그린'],
  },
  {
    key: 'amber',
    label: 'Amber',
    hex: '#f59e0b',
    tokens: ['amber', 'yellow', 'orange', 'gold', '노란', '노랑', '주황', '황색', '오렌지', '옐로우'],
  },
  {
    key: 'violet',
    label: 'Violet',
    hex: '#8b5cf6',
    tokens: ['violet', 'purple', 'lavender', '보라', '자색', '퍼플', '바이올렛'],
  },
  {
    key: 'teal',
    label: 'Cyan',
    hex: '#06b6d4',
    tokens: ['teal', 'cyan', 'sky', 'aqua', '청록', '하늘', '시안', '민트'],
  },
  {
    key: 'zinc',
    label: 'Ivory',
    hex: '#e4e4e7',
    tokens: ['white', 'ivory', 'silver', 'gray', 'grey', '흰', '하얀', '백색', '회색', '화이트'],
  },
  {
    key: 'charcoal',
    label: 'Charcoal',
    hex: '#52525b',
    tokens: ['black', 'dark', 'charcoal', '검정', '검은', '흑색', '블랙'],
  },
];

const CYLINDER_TOKENS = [
  'cylinder',
  'puck',
  'can',
  'cup',
  'disc',
  'disk',
  'bottle',
  'drum',
  '원기둥',
  '원통',
  '퍽',
  '캔',
  '컵',
  '디스크',
  '병',
];

const STACK_TOKENS = [
  'stack',
  'on top',
  'onto',
  'tower',
  'pile',
  'place on',
  'put on',
  '쌓',
  '올려',
  '위에',
  '위로',
  '스택',
  '겹쳐',
];

const PUSH_TOKENS = [
  'push',
  'slide',
  'shove',
  'nudge',
  'sweep',
  '밀어',
  '밀기',
  '밀',
  '슬라이드',
  '푸시',
  '굴려',
];

const DISTRACTOR_TOKENS = [
  'distractor',
  'clutter',
  'obstacle',
  'extra',
  'crowd',
  'among',
  'multi',
  '방해',
  '장애물',
  '혼동',
  '추가',
  '여러',
  '디스트랙터',
];

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function halfHeightForShape(shape: ObjectShape, size: number): number {
  return shape === 'cylinder' ? size * 0.36 : size * 0.5;
}

function clampReachablePoint(pos: Vec3, yFixed: number): Vec3 {
  let x = clamp(pos.x, -0.105, 0.105);
  let z = clamp(pos.z, 0.125, 0.205);
  const r = Math.hypot(x, z);
  if (r > 0.215) {
    const s = 0.215 / r;
    x *= s;
    z *= s;
  } else if (r < 0.125) {
    const s = 0.125 / Math.max(r, 1e-4);
    x *= s;
    z *= s;
  }
  return {
    x: Number(x.toFixed(4)),
    y: Number(yFixed.toFixed(4)),
    z: Number(z.toFixed(4)),
  };
}

function containsAny(text: string, tokens: string[]): boolean {
  return tokens.some((tok) => text.includes(tok));
}

function detectColorsInOrder(text: string): ColorEntry[] {
  const hits: Array<{ index: number; entry: ColorEntry }> = [];
  for (const entry of COLOR_PALETTE) {
    let bestIdx = -1;
    for (const tok of entry.tokens) {
      const idx = text.indexOf(tok);
      if (idx !== -1 && (bestIdx === -1 || idx < bestIdx)) {
        bestIdx = idx;
      }
    }
    if (bestIdx !== -1) {
      hits.push({ index: bestIdx, entry });
    }
  }
  hits.sort((a, b) => a.index - b.index);
  return hits.map((h) => h.entry);
}

function detectShape(text: string, fallback: ObjectShape): ObjectShape {
  if (containsAny(text, CYLINDER_TOKENS)) {
    return 'cylinder';
  }
  return fallback;
}

function detectTaskKind(text: string): TaskKind {
  if (containsAny(text, STACK_TOKENS)) {
    return 'stack';
  }
  if (containsAny(text, PUSH_TOKENS)) {
    return 'push';
  }
  return 'pick_place';
}

function extractAnchorFromClause(clause: string, fallback: Vec3): Vec3 {
  let x = fallback.x;
  let z = fallback.z;
  if (containsAny(clause, ['left', '왼쪽', '좌측', '좌'])) {
    x = -0.072;
  } else if (containsAny(clause, ['right', '오른쪽', '우측', '우'])) {
    x = 0.072;
  } else if (containsAny(clause, ['center', 'middle', '가운데', '중앙'])) {
    x = 0.0;
  }

  if (containsAny(clause, ['front', 'near', 'close', '앞', '가까운'])) {
    z = 0.145;
  } else if (containsAny(clause, ['back', 'far', 'rear', '뒤', '안쪽', '먼'])) {
    z = 0.192;
  }
  return { x, y: fallback.y, z };
}

function splitTargetAndDestinationClauses(normalized: string): { targetClause: string; destClause: string } {
  const splitters = [' onto ', ' into ', ' to ', ' on ', ' 위에 ', ' 위로 ', ' 으로 ', ' 로 ', ' 에 '];
  for (const sep of splitters) {
    const idx = normalized.indexOf(sep);
    if (idx > 0) {
      return {
        targetClause: normalized.slice(0, idx),
        destClause: normalized.slice(idx + sep.length),
      };
    }
  }
  const objMarker = normalized.search(/(을|를)\s/);
  if (objMarker > 0) {
    return {
      targetClause: normalized.slice(0, objMarker + 1),
      destClause: normalized.slice(objMarker + 1),
    };
  }
  return { targetClause: normalized, destClause: '' };
}

function pickUnusedColor(usedKeys: Set<string>): ColorEntry {
  for (const entry of COLOR_PALETTE) {
    if (!usedKeys.has(entry.key) && entry.key !== 'green') {
      return entry;
    }
  }
  return COLOR_PALETTE[3];
}

function makeSceneId(taskKind: TaskKind, prompt: string): string {
  let hash = 2166136261;
  for (let i = 0; i < prompt.length; i++) {
    hash ^= prompt.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  const hex = (hash >>> 0).toString(16).slice(0, 6);
  return `agent-${taskKind}-${hex}`;
}

export function synthesizeSceneFromGoalPrompt(prompt: string): SceneSpec {
  const cleanPrompt = prompt.trim() || 'Pick red cube to green zone';
  const normalized = cleanPrompt.toLowerCase();
  const taskKind = detectTaskKind(normalized);
  const { targetClause, destClause } = splitTargetAndDestinationClauses(normalized);

  const allColors = detectColorsInOrder(normalized);
  const targetColors = detectColorsInOrder(targetClause);
  const destColors = detectColorsInOrder(destClause);

  const defaultTargetColor =
    taskKind === 'push' ? COLOR_PALETTE[5] : taskKind === 'stack' ? COLOR_PALETTE[3] : COLOR_PALETTE[0];
  const defaultDestColor =
    taskKind === 'stack' ? COLOR_PALETTE[1] : taskKind === 'push' ? COLOR_PALETTE[3] : COLOR_PALETTE[2];

  const targetColor = targetColors[0] ?? allColors[0] ?? defaultTargetColor;
  let destColor = destColors[0] ?? allColors.find((c) => c.key !== targetColor.key) ?? defaultDestColor;
  if (taskKind === 'stack' && destColor.key === targetColor.key) {
    destColor = COLOR_PALETTE.find((c) => c.key !== targetColor.key && c.key !== 'green') ?? COLOR_PALETTE[1];
  }

  const defaultShape: ObjectShape = taskKind === 'push' ? 'cylinder' : 'cube';
  const targetShape = detectShape(targetClause || normalized, defaultShape);
  const destShape = detectShape(destClause, 'cube');
  const hasDistractor = containsAny(normalized, DISTRACTOR_TOKENS);

  const targetSize =
    taskKind === 'push'
      ? 0.032
      : taskKind === 'stack'
        ? 0.026
        : targetShape === 'cylinder'
          ? 0.03
          : 0.028;
  const targetHalfH = halfHeightForShape(targetShape, targetSize);

  const defaultTargetPos: Vec3 =
    taskKind === 'push'
      ? { x: -0.058, y: targetHalfH, z: 0.168 }
      : { x: -0.072, y: targetHalfH, z: 0.165 };
  const defaultDestPos: Vec3 =
    taskKind === 'push'
      ? { x: 0.066, y: 0.001, z: 0.168 }
      : { x: 0.072, y: 0.001, z: 0.165 };

  const rawTargetPos = extractAnchorFromClause(targetClause, defaultTargetPos);
  const rawDestPos = extractAnchorFromClause(destClause, defaultDestPos);

  let targetPos = clampReachablePoint(rawTargetPos, targetHalfH);
  let destPos = clampReachablePoint(rawDestPos, taskKind === 'stack' ? 0.015 : 0.001);

  if (Math.hypot(targetPos.x - destPos.x, targetPos.z - destPos.z) < 0.085) {
    targetPos = clampReachablePoint({ x: -0.072, y: targetHalfH, z: 0.165 }, targetHalfH);
    destPos = clampReachablePoint(
      { x: 0.072, y: taskKind === 'stack' ? 0.015 : 0.001, z: 0.165 },
      taskKind === 'stack' ? 0.015 : 0.001
    );
  }

  const objects: SceneObjectSpec[] = [
    {
      id: 'target_obj',
      label: `${targetColor.label} ${targetShape === 'cylinder' ? 'Puck' : 'Cube'}`,
      shape: targetShape,
      color: targetColor.hex,
      size: targetSize,
      spawnCenter: targetPos,
      spawnJitterX: 0.02,
      spawnJitterZ: 0.016,
    },
  ];

  const zones: GoalZone[] = [];
  let destinationZoneId: string | undefined;
  let destinationObjectId: string | undefined;

  if (taskKind === 'stack') {
    const baseSize = 0.03;
    const baseHalfH = halfHeightForShape(destShape, baseSize);
    objects.push({
      id: 'base_obj',
      label: `${destColor.label} ${destShape === 'cylinder' ? 'Base' : 'Base'}`,
      shape: destShape,
      color: destColor.hex,
      size: baseSize,
      spawnCenter: clampReachablePoint(destPos, baseHalfH),
      spawnJitterX: 0.01,
      spawnJitterZ: 0.01,
    });
    destinationObjectId = 'base_obj';
  } else {
    destinationZoneId = 'goal_zone';
    zones.push({
      id: 'goal_zone',
      label: `${destColor.label} Zone`,
      color: destColor.hex,
      position: { x: destPos.x, y: 0.001, z: destPos.z },
      radius: taskKind === 'push' ? 0.042 : 0.038,
    });
  }

  const usedColors = new Set<string>([targetColor.key, destColor.key]);
  if (hasDistractor) {
    const d1Color = pickUnusedColor(usedColors);
    usedColors.add(d1Color.key);
    const d1Shape: ObjectShape = targetShape === 'cube' ? 'cylinder' : 'cube';
    const d1Size = 0.026;
    objects.push({
      id: 'distractor_1',
      label: `${d1Color.label} Distractor`,
      shape: d1Shape,
      color: d1Color.hex,
      size: d1Size,
      spawnCenter: clampReachablePoint({ x: 0.0, y: halfHeightForShape(d1Shape, d1Size), z: 0.212 }, halfHeightForShape(d1Shape, d1Size)),
      spawnJitterX: 0.012,
      spawnJitterZ: 0.008,
    });
    if (containsAny(normalized, ['clutter', 'crowd', 'multi', '여러'])) {
      const d2Color = pickUnusedColor(usedColors);
      usedColors.add(d2Color.key);
      const d2Size = 0.026;
      objects.push({
        id: 'distractor_2',
        label: `${d2Color.label} Distractor`,
        shape: 'cube',
        color: d2Color.hex,
        size: d2Size,
        spawnCenter: clampReachablePoint({ x: 0.0, y: d2Size * 0.5, z: 0.125 }, d2Size * 0.5),
        spawnJitterX: 0.01,
        spawnJitterZ: 0.006,
      });
    }
  }

  const taskLabelMap: Record<TaskKind, string> = {
    pick_place: 'Pick & Place',
    stack: 'Precision Stack',
    push: 'Contact Push',
  };

  return {
    id: makeSceneId(taskKind, cleanPrompt),
    name: `${taskLabelMap[taskKind]} · ${targetColor.label}`,
    subtitle:
      taskKind === 'stack'
        ? `Stack ${targetColor.label.toLowerCase()} onto ${destColor.label.toLowerCase()} base`
        : taskKind === 'push'
          ? `Slide ${targetColor.label.toLowerCase()} object into ${destColor.label.toLowerCase()} target`
          : `Grasp ${targetColor.label.toLowerCase()} object and place on ${destColor.label.toLowerCase()} pad`,
    goalText: cleanPrompt,
    taskKind,
    targetObjectId: 'target_obj',
    destinationZoneId,
    destinationObjectId,
    objects,
    zones,
  };
}

function sanitizeLLMSceneSpec(raw: unknown, fallback: SceneSpec): SceneSpec {
  if (!raw || typeof raw !== 'object') {
    return fallback;
  }
  const obj = raw as Record<string, unknown>;
  const taskKind: TaskKind =
    obj.taskKind === 'stack' || obj.taskKind === 'push' || obj.taskKind === 'pick_place'
      ? obj.taskKind
      : fallback.taskKind;

  const rawObjects = Array.isArray(obj.objects) ? obj.objects : [];
  const parsedObjects: SceneObjectSpec[] = rawObjects
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .slice(0, 4)
    .map((item, idx) => {
      const shape: ObjectShape = item.shape === 'cylinder' ? 'cylinder' : 'cube';
      const size = clamp(typeof item.size === 'number' ? item.size : 0.028, 0.024, 0.034);
      const halfH = halfHeightForShape(shape, size);
      const centerRaw = (item.spawnCenter ?? {}) as Record<string, unknown>;
      const center = clampReachablePoint(
        {
          x: typeof centerRaw.x === 'number' ? centerRaw.x : idx === 0 ? -0.072 : 0.068,
          y: halfH,
          z: typeof centerRaw.z === 'number' ? centerRaw.z : 0.165,
        },
        halfH
      );
      return {
        id: typeof item.id === 'string' && item.id.trim() ? item.id.trim() : `obj_${idx}`,
        label: typeof item.label === 'string' && item.label.trim() ? item.label.trim() : `Object ${idx + 1}`,
        shape,
        color:
          typeof item.color === 'string' && /^#[0-9a-fA-F]{6}$/.test(item.color)
            ? item.color
            : COLOR_PALETTE[idx % COLOR_PALETTE.length].hex,
        size,
        spawnCenter: center,
        spawnJitterX: clamp(typeof item.spawnJitterX === 'number' ? item.spawnJitterX : 0.018, 0, 0.024),
        spawnJitterZ: clamp(typeof item.spawnJitterZ === 'number' ? item.spawnJitterZ : 0.016, 0, 0.02),
      };
    });

  if (parsedObjects.length === 0) {
    return fallback;
  }

  const rawZones = Array.isArray(obj.zones) ? obj.zones : [];
  const parsedZones: GoalZone[] = rawZones
    .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === 'object'))
    .slice(0, 2)
    .map((item, idx) => {
      const posRaw = (item.position ?? {}) as Record<string, unknown>;
      const pos = clampReachablePoint(
        {
          x: typeof posRaw.x === 'number' ? posRaw.x : 0.072,
          y: 0.001,
          z: typeof posRaw.z === 'number' ? posRaw.z : 0.165,
        },
        0.001
      );
      return {
        id: typeof item.id === 'string' && item.id.trim() ? item.id.trim() : `zone_${idx}`,
        label: typeof item.label === 'string' && item.label.trim() ? item.label.trim() : 'Goal Zone',
        color:
          typeof item.color === 'string' && /^#[0-9a-fA-F]{6}$/.test(item.color)
            ? item.color
            : '#10b981',
        position: pos,
        radius: clamp(typeof item.radius === 'number' ? item.radius : 0.038, 0.032, 0.048),
      };
    });

  const targetObjectId =
    typeof obj.targetObjectId === 'string' && parsedObjects.some((o) => o.id === obj.targetObjectId)
      ? obj.targetObjectId
      : parsedObjects[0].id;

  let destinationObjectId =
    typeof obj.destinationObjectId === 'string' &&
    parsedObjects.some((o) => o.id === obj.destinationObjectId && o.id !== targetObjectId)
      ? obj.destinationObjectId
      : undefined;

  if (taskKind === 'stack' && !destinationObjectId) {
    const other = parsedObjects.find((o) => o.id !== targetObjectId);
    if (other) {
      destinationObjectId = other.id;
    } else {
      return fallback;
    }
  }

  let destinationZoneId =
    typeof obj.destinationZoneId === 'string' && parsedZones.some((z) => z.id === obj.destinationZoneId)
      ? obj.destinationZoneId
      : parsedZones[0]?.id;

  if (taskKind !== 'stack' && !destinationZoneId) {
    parsedZones.push(...fallback.zones);
    destinationZoneId = parsedZones[0]?.id;
  }

  return {
    id: makeSceneId(taskKind, fallback.goalText),
    name: typeof obj.name === 'string' && obj.name.trim() ? obj.name.trim() : fallback.name,
    subtitle: typeof obj.subtitle === 'string' && obj.subtitle.trim() ? obj.subtitle.trim() : fallback.subtitle,
    goalText: fallback.goalText,
    taskKind,
    targetObjectId,
    destinationZoneId: taskKind === 'stack' ? undefined : destinationZoneId,
    destinationObjectId: taskKind === 'stack' ? destinationObjectId : undefined,
    objects: parsedObjects,
    zones: taskKind === 'stack' ? [] : parsedZones.length > 0 ? parsedZones : fallback.zones,
  };
}

export async function synthesizeSceneWithOptionalLLM(
  prompt: string,
  config?: Partial<OptionalLLMConfig>
): Promise<SceneSynthesisResult> {
  const localSpec = synthesizeSceneFromGoalPrompt(prompt);
  const apiKey = config?.apiKey?.trim() ?? '';
  if (!apiKey) {
    return {
      spec: localSpec,
      mode: 'local',
      note: 'Synthesized locally with zero-key bilingual scene parser.',
    };
  }

  const baseUrl = (config?.baseUrl?.trim() || 'https://api.openai.com/v1').replace(/\/+$/, '');
  const model = config?.model?.trim() || 'gpt-4o-mini';

  const systemPrompt = [
    'Return ONLY a single JSON object matching SceneSpec for a tabletop SO-101 6-DOF robot.',
    'Reachable table coordinates: x in [-0.10, 0.10], z in [0.13, 0.20], table y = 0.',
    'Keep object sizes between 0.025 and 0.032, spawnCenter.y = size / 2 for cube or size * 0.36 for cylinder, and separate target and destination by at least 0.11m.',
    'Fields: name, subtitle, taskKind ("pick_place"|"stack"|"push"), targetObjectId, destinationZoneId, destinationObjectId, objects([{id,label,shape("cube"|"cylinder"),color("#rrggbb"),size,spawnCenter:{x,y,z},spawnJitterX,spawnJitterZ}]), zones([{id,label,color("#rrggbb"),position:{x,y,z},radius}]).',
  ].join(' ');

  try {
    const response = await fetch(`${baseUrl}/chat/completions`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`,
      },
      body: JSON.stringify({
        model,
        temperature: 0.2,
        response_format: { type: 'json_object' },
        messages: [
          { role: 'system', content: systemPrompt },
          { role: 'user', content: prompt.trim() || 'Pick red cube to green zone' },
        ],
      }),
    });

    if (!response.ok) {
      return {
        spec: localSpec,
        mode: 'local',
        note: `LLM endpoint returned HTTP ${response.status}; fell back to local parser.`,
      };
    }

    const payload = (await response.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
    };
    const content = payload.choices?.[0]?.message?.content ?? '';
    const jsonMatch = content.match(/\{[\s\S]*\}/);
    if (!jsonMatch) {
      return {
        spec: localSpec,
        mode: 'local',
        note: 'LLM response contained no JSON object; fell back to local parser.',
      };
    }
    const parsed = JSON.parse(jsonMatch[0]) as unknown;
    const sanitized = sanitizeLLMSceneSpec(parsed, localSpec);
    return {
      spec: sanitized,
      mode: 'llm',
      note: `Synthesized via ${model}.`,
    };
  } catch (error) {
    const reason = error instanceof Error ? error.message : String(error);
    return {
      spec: localSpec,
      mode: 'local',
      note: `LLM request failed (${reason}); fell back to local parser.`,
    };
  }
}
