import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { RoundedBoxGeometry } from 'three/examples/jsm/geometries/RoundedBoxGeometry.js';
import {
  ArenaMode,
  BenchId,
  BenchState,
  DualCameraObservation,
  EnergyGridSample,
  GoalZone,
  OBS_SIZE,
  SceneObjectState,
  Vec3,
} from '../lib/contracts';
import {
  SO101_GEOMETRY,
  computeForwardKinematics,
  computeJawHalfGap,
} from './so101Kinematics';
import { RapierPhysicsWorld, getObjectHalfHeight } from './physicsWorld';

export interface ViewportOverlayData {
  predictedFutureJoints?: number[][];
  cemCandidateSequences?: number[][][];
  energyGrid?: EnergyGridSample[];
}

export interface ViewportOverlayOptions {
  showGhostArm: boolean;
  showEnergyHeatmap: boolean;
}

export interface DomainRandomizationConfig {
  enabled: boolean;
  lightingJitter: number;
  cameraJitter: number;
}

export type ViewportBenchSide = 'primary' | 'secondary' | BenchId;

export interface ViewportInteractionCallbacks {
  onTableClick?: (point: Vec3, bench: 'primary' | 'secondary') => void;
  onObjectGrabStart?: (objectId: string, bench: 'primary' | 'secondary') => void;
  onObjectGrabMove?: (point: Vec3, bench: 'primary' | 'secondary') => void;
  onObjectGrabEnd?: (throwVelocity: Vec3, bench: 'primary' | 'secondary', lastPoint?: Vec3) => void;
}

interface ArmJointNodes {
  root: THREE.Group;
  panGroup: THREE.Group;
  liftGroup: THREE.Group;
  elbowGroup: THREE.Group;
  wristGroup: THREE.Group;
  rollGroup: THREE.Group;
  leftJaw: THREE.Object3D;
  rightJaw: THREE.Object3D;
}

interface BenchInterpState {
  initialized: boolean;
  snapNext: boolean;
  lastRenderMs: number;
  joints: number[];
  jawHalfGap: number;
  objectPositions: Map<string, THREE.Vector3>;
  objectQuaternions: Map<string, THREE.Quaternion>;
}

interface BenchRig {
  side: 'primary' | 'secondary';
  root: THREE.Group;
  arm: ArmJointNodes;
  ghostArm: ArmJointNodes;
  trajectoryGroup: THREE.Group;
  overheadCamera: THREE.PerspectiveCamera;
  wristCamera: THREE.PerspectiveCamera;
  objectMeshes: Map<string, THREE.Mesh>;
  zoneMeshes: Map<string, THREE.Group>;
  energyMesh: THREE.Mesh;
  energyCanvas: HTMLCanvasElement;
  energyCtx: CanvasRenderingContext2D;
  energyTexture: THREE.CanvasTexture;
  hoverRing: THREE.Mesh;
  labelMesh: THREE.Mesh;
  labelCanvas: HTMLCanvasElement;
  labelTexture: THREE.CanvasTexture;
  tableMat: THREE.MeshStandardMaterial;
  overlayData: ViewportOverlayData;
  lastPaintedEnergyGrid?: EnergyGridSample[];
  lastFutureJoints?: number[][];
  lastCemSequences?: number[][][];
  lastShowGhostArm?: boolean;
  interp: BenchInterpState;
}

interface DragSample {
  pos: Vec3;
  timeMs: number;
}

const HEATMAP_X_MIN = -0.175;
const HEATMAP_X_MAX = 0.175;
const HEATMAP_Z_MIN = 0.065;
const HEATMAP_Z_MAX = 0.255;
const COMPARE_BENCH_OFFSET = 0.26;

function createBeveledLinkGeometry(width: number, height: number, depth: number): THREE.ExtrudeGeometry {
  const hw = width * 0.5;
  const hh = height * 0.5;
  const r = Math.min(hw, hh) * 0.28;
  const shape = new THREE.Shape();
  shape.moveTo(-hw + r, -hh);
  shape.lineTo(hw - r, -hh);
  shape.quadraticCurveTo(hw, -hh, hw, -hh + r);
  shape.lineTo(hw, hh - r);
  shape.quadraticCurveTo(hw, hh, hw - r, hh);
  shape.lineTo(-hw + r, hh);
  shape.quadraticCurveTo(-hw, hh, -hw, hh - r);
  shape.lineTo(-hw, -hh + r);
  shape.quadraticCurveTo(-hw, -hh, -hw + r, -hh);

  const bevel = Math.min(width, depth) * 0.12;
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: Math.max(0.002, depth - bevel * 2),
    bevelEnabled: true,
    bevelThickness: bevel,
    bevelSize: bevel,
    bevelSegments: 3,
  });
  geo.center();
  return geo;
}

function createBenchMatTexture(): THREE.CanvasTexture {
  const w = 1024;
  const h = 768;
  const canvas = document.createElement('canvas');
  canvas.width = w;
  canvas.height = h;
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.fillStyle = '#121216';
    ctx.fillRect(0, 0, w, h);

    const grad = ctx.createRadialGradient(w * 0.5, h * 0.52, 40, w * 0.5, h * 0.52, w * 0.58);
    grad.addColorStop(0, '#19191f');
    grad.addColorStop(1, '#0e0e11');
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.035)';
    ctx.lineWidth = 1;
    const step = 32;
    for (let x = step; x < w; x += step) {
      ctx.beginPath();
      ctx.moveTo(x + 0.5, 24);
      ctx.lineTo(x + 0.5, h - 24);
      ctx.stroke();
    }
    for (let y = step; y < h; y += step) {
      ctx.beginPath();
      ctx.moveTo(24, y + 0.5);
      ctx.lineTo(w - 24, y + 0.5);
      ctx.stroke();
    }

    ctx.fillStyle = 'rgba(255, 255, 255, 0.12)';
    for (let x = step * 2; x < w - step; x += step * 2) {
      for (let y = step * 2; y < h - step; y += step * 2) {
        ctx.fillRect(x - 1, y - 1, 2, 2);
      }
    }

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.14)';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(20, 20, w - 40, h - 40);

    ctx.strokeStyle = 'rgba(255, 255, 255, 0.08)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(w * 0.5, h * 0.23, 370, 0.22 * Math.PI, 0.78 * Math.PI);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  return tex;
}

function drawBenchPlaqueTexture(
  canvas: HTMLCanvasElement,
  label: string,
  accent: boolean
): void {
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  const w = canvas.width;
  const h = canvas.height;
  ctx.clearRect(0, 0, w, h);

  ctx.fillStyle = '#111114';
  ctx.beginPath();
  ctx.roundRect(4, 4, w - 8, h - 8, 12);
  ctx.fill();

  ctx.strokeStyle = accent ? 'rgba(52, 211, 153, 0.48)' : 'rgba(255, 255, 255, 0.18)';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.roundRect(4, 4, w - 8, h - 8, 12);
  ctx.stroke();

  ctx.fillStyle = accent ? '#34d399' : '#a1a1aa';
  ctx.beginPath();
  ctx.arc(34, h * 0.5, 6, 0, Math.PI * 2);
  ctx.fill();

  ctx.fillStyle = accent ? '#fafafa' : '#d4d4d8';
  ctx.font = '600 26px ui-sans-serif, system-ui, -apple-system, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.textAlign = 'left';
  ctx.fillText(label.toUpperCase(), 54, h * 0.5 + 1);
}

function addGhostOutline(mesh: THREE.Mesh, edgeMat: THREE.LineBasicMaterial): void {
  const edges = new THREE.EdgesGeometry(mesh.geometry, 24);
  const line = new THREE.LineSegments(edges, edgeMat);
  mesh.add(line);
}

export class StudioViewportRenderer {
  private container: HTMLElement;
  private renderer: THREE.WebGLRenderer;
  private scene: THREE.Scene;
  private envRenderTarget: THREE.WebGLRenderTarget;
  private mainCamera: THREE.PerspectiveCamera;
  private controls: OrbitControls;
  private obsRenderTarget: THREE.WebGLRenderTarget;
  private obsPixelBuffer: Uint8Array;

  private keyLight: THREE.DirectionalLight;
  private fillLight: THREE.DirectionalLight;
  private rimLight: THREE.DirectionalLight;
  private benchMatTexture: THREE.CanvasTexture;

  private primaryBench: BenchRig;
  private secondaryBench: BenchRig;
  private arenaMode: ArenaMode = 'single';
  private overlayOptions: ViewportOverlayOptions = {
    showGhostArm: true,
    showEnergyHeatmap: true,
  };

  private cameraLerpActive = false;
  private cameraTargetPos = new THREE.Vector3(0.36, 0.45, 0.74);
  private controlsTargetPos = new THREE.Vector3(0, 0.044, 0.13);

  private callbacks: ViewportInteractionCallbacks;
  private raycaster = new THREE.Raycaster();
  private tablePlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);
  private dragPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.032);
  private pointerDownPos = { x: 0, y: 0 };
  private draggingBench: 'primary' | 'secondary' | null = null;
  private draggingObjectId: string | null = null;
  private dragSamples: DragSample[] = [];
  private resizeObserver: ResizeObserver;
  private disposed = false;

  constructor(container: HTMLElement, callbacks?: ViewportInteractionCallbacks) {
    this.container = container;
    this.callbacks = callbacks ?? {};

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      alpha: false,
      powerPreference: 'high-performance',
      preserveDrawingBuffer: true,
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(container.clientWidth || 1000, container.clientHeight || 700);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.innerHTML = '';
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#09090b');
    this.scene.fog = new THREE.Fog('#09090b', 2.0, 4.4);

    const pmrem = new THREE.PMREMGenerator(this.renderer);
    const roomEnv = new RoomEnvironment();
    this.envRenderTarget = pmrem.fromScene(roomEnv, 0.04);
    this.scene.environment = this.envRenderTarget.texture;
    this.scene.environmentIntensity = 0.65;
    roomEnv.dispose();
    pmrem.dispose();

    const aspect = (container.clientWidth || 1000) / Math.max(1, container.clientHeight || 700);
    this.mainCamera = new THREE.PerspectiveCamera(40, aspect, 0.01, 10);
    this.mainCamera.position.copy(this.cameraTargetPos);

    this.controls = new OrbitControls(this.mainCamera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.075;
    this.controls.target.copy(this.controlsTargetPos);
    this.controls.minDistance = 0.22;
    this.controls.maxDistance = 1.9;
    this.controls.maxPolarAngle = Math.PI * 0.482;
    this.controls.addEventListener('start', () => {
      this.cameraLerpActive = false;
    });
    this.controls.update();

    this.obsRenderTarget = new THREE.WebGLRenderTarget(OBS_SIZE, OBS_SIZE, {
      minFilter: THREE.LinearFilter,
      magFilter: THREE.LinearFilter,
      format: THREE.RGBAFormat,
      type: THREE.UnsignedByteType,
    });
    this.obsPixelBuffer = new Uint8Array(OBS_SIZE * OBS_SIZE * 4);

    const hemi = new THREE.HemisphereLight('#f4f4f5', '#18181b', 0.65);
    this.scene.add(hemi);

    this.keyLight = new THREE.DirectionalLight('#fffcf7', 1.85);
    this.keyLight.position.set(0.42, 0.78, 0.46);
    this.keyLight.castShadow = true;
    this.keyLight.shadow.mapSize.set(2048, 2048);
    this.keyLight.shadow.camera.near = 0.08;
    this.keyLight.shadow.camera.far = 2.6;
    const d = 0.62;
    this.keyLight.shadow.camera.left = -d;
    this.keyLight.shadow.camera.right = d;
    this.keyLight.shadow.camera.top = d;
    this.keyLight.shadow.camera.bottom = -d;
    this.keyLight.shadow.bias = -0.0005;
    this.keyLight.shadow.normalBias = 0.006;
    this.scene.add(this.keyLight);

    this.fillLight = new THREE.DirectionalLight('#dbeafe', 0.55);
    this.fillLight.position.set(-0.55, 0.42, 0.22);
    this.scene.add(this.fillLight);

    this.rimLight = new THREE.DirectionalLight('#fafafa', 0.65);
    this.rimLight.position.set(0.0, 0.36, -0.58);
    this.scene.add(this.rimLight);

    const floorBackdrop = new THREE.Mesh(
      new THREE.PlaneGeometry(6, 6),
      new THREE.MeshStandardMaterial({
        color: '#09090b',
        roughness: 0.94,
        metalness: 0.05,
      })
    );
    floorBackdrop.rotation.x = -Math.PI / 2;
    floorBackdrop.position.y = -0.048;
    floorBackdrop.receiveShadow = true;
    this.scene.add(floorBackdrop);

    this.benchMatTexture = createBenchMatTexture();

    this.primaryBench = this.createBenchRig('primary', 'INTACT + SADL', true);
    this.secondaryBench = this.createBenchRig('secondary', 'VANILLA JEPA', false);
    this.scene.add(this.primaryBench.root);
    this.scene.add(this.secondaryBench.root);

    this.applyArenaLayout(false);

    const dom = this.renderer.domElement;
    dom.addEventListener('pointerdown', this.handlePointerDown);
    dom.addEventListener('pointermove', this.handlePointerMove);
    dom.addEventListener('pointerup', this.handlePointerUp);
    dom.addEventListener('pointercancel', this.handlePointerUp);

    this.resizeObserver = new ResizeObserver(() => this.handleResize());
    this.resizeObserver.observe(container);
  }

  private createBenchRig(
    side: 'primary' | 'secondary',
    label: string,
    accent: boolean
  ): BenchRig {
    const root = new THREE.Group();

    const tableMat = new THREE.MeshStandardMaterial({
      map: this.benchMatTexture,
      roughness: 0.78,
      metalness: 0.14,
    });
    const tableSurface = new THREE.Mesh(new RoundedBoxGeometry(0.45, 0.022, 0.35, 3, 0.004), tableMat);
    tableSurface.position.set(0, -0.011, 0.12);
    tableSurface.receiveShadow = true;
    root.add(tableSurface);

    const bezelMat = new THREE.MeshStandardMaterial({
      color: '#27272a',
      roughness: 0.32,
      metalness: 0.78,
    });
    const plinth = new THREE.Mesh(new RoundedBoxGeometry(0.462, 0.026, 0.362, 2, 0.004), bezelMat);
    plinth.position.set(0, -0.025, 0.12);
    plinth.receiveShadow = true;
    plinth.castShadow = true;
    root.add(plinth);

    const arm = this.buildSO101Arm(false);
    root.add(arm.root);

    const ghostArm = this.buildSO101Arm(true);
    ghostArm.root.visible = false;
    root.add(ghostArm.root);

    const trajectoryGroup = new THREE.Group();
    root.add(trajectoryGroup);

    const overheadCamera = new THREE.PerspectiveCamera(46, 1, 0.02, 3.5);
    overheadCamera.position.set(0.0, 0.255, 0.222);
    overheadCamera.lookAt(0, 0.014, 0.165);
    root.add(overheadCamera);

    const wristCamera = new THREE.PerspectiveCamera(64, 1, 0.008, 2.2);
    wristCamera.position.set(0, 0.012, -0.021);
    wristCamera.rotation.set(Math.PI / 2 - 0.18, 0, 0);
    arm.rollGroup.add(wristCamera);

    const energyCanvas = document.createElement('canvas');
    energyCanvas.width = 256;
    energyCanvas.height = 192;
    const energyCtx = energyCanvas.getContext('2d')!;
    const energyTexture = new THREE.CanvasTexture(energyCanvas);
    energyTexture.colorSpace = THREE.SRGBColorSpace;
    energyTexture.minFilter = THREE.LinearFilter;
    energyTexture.magFilter = THREE.LinearFilter;
    energyTexture.anisotropy = 8;

    const energyMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(HEATMAP_X_MAX - HEATMAP_X_MIN, HEATMAP_Z_MAX - HEATMAP_Z_MIN),
      new THREE.MeshBasicMaterial({
        map: energyTexture,
        transparent: true,
        depthWrite: false,
        opacity: 0.92,
      })
    );
    energyMesh.rotation.x = -Math.PI / 2;
    energyMesh.position.set(
      (HEATMAP_X_MIN + HEATMAP_X_MAX) * 0.5,
      0.0014,
      (HEATMAP_Z_MIN + HEATMAP_Z_MAX) * 0.5
    );
    energyMesh.visible = false;
    root.add(energyMesh);

    const hoverRing = new THREE.Mesh(
      new THREE.RingGeometry(0.021, 0.0255, 36),
      new THREE.MeshBasicMaterial({
        color: '#fafafa',
        transparent: true,
        opacity: 0.72,
        side: THREE.DoubleSide,
        depthWrite: false,
      })
    );
    hoverRing.rotation.x = -Math.PI / 2;
    hoverRing.position.y = 0.0022;
    hoverRing.visible = false;
    root.add(hoverRing);

    const labelCanvas = document.createElement('canvas');
    labelCanvas.width = 360;
    labelCanvas.height = 68;
    drawBenchPlaqueTexture(labelCanvas, label, accent);
    const labelTexture = new THREE.CanvasTexture(labelCanvas);
    labelTexture.colorSpace = THREE.SRGBColorSpace;
    labelTexture.anisotropy = 4;

    const labelMesh = new THREE.Mesh(
      new THREE.PlaneGeometry(0.165, 0.031),
      new THREE.MeshBasicMaterial({
        map: labelTexture,
        transparent: true,
        depthWrite: false,
      })
    );
    labelMesh.rotation.x = -Math.PI / 2;
    labelMesh.position.set(0, 0.0018, 0.273);
    labelMesh.visible = false;
    root.add(labelMesh);

    return {
      side,
      root,
      arm,
      ghostArm,
      trajectoryGroup,
      overheadCamera,
      wristCamera,
      objectMeshes: new Map(),
      zoneMeshes: new Map(),
      energyMesh,
      energyCanvas,
      energyCtx,
      energyTexture,
      hoverRing,
      labelMesh,
      labelCanvas,
      labelTexture,
      tableMat,
      overlayData: {},
      interp: {
        initialized: false,
        snapNext: true,
        lastRenderMs: 0,
        joints: [0, 0.06, 1.32, 1.62, 0, 0.95],
        jawHalfGap: computeJawHalfGap(0.95),
        objectPositions: new Map(),
        objectQuaternions: new Map(),
      },
    };
  }

  private buildSO101Arm(isGhost: boolean): ArmJointNodes {
    const root = new THREE.Group();
    const {
      baseHeight,
      upperArmLength,
      forearmLength,
      palmOffset,
      jawLength,
      jawThickness,
      jawDepth,
      jawCenterLocalY,
    } = SO101_GEOMETRY;

    const printedMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: '#e4e4e7',
          transparent: true,
          opacity: 0.16,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: '#e7e5e4',
          roughness: 0.36,
          metalness: 0.08,
        });

    const servoMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: '#a7f3d0',
          transparent: true,
          opacity: 0.14,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: '#18181b',
          roughness: 0.28,
          metalness: 0.74,
        });

    const bracketMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: '#d4d4d8',
          transparent: true,
          opacity: 0.15,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: '#27272a',
          roughness: 0.34,
          metalness: 0.68,
        });

    const bearingMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: '#34d399',
          transparent: true,
          opacity: 0.35,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: '#d6c3a5',
          roughness: 0.22,
          metalness: 0.88,
        });

    const rubberMat = isGhost
      ? new THREE.MeshBasicMaterial({
          color: '#34d399',
          transparent: true,
          opacity: 0.25,
          depthWrite: false,
        })
      : new THREE.MeshStandardMaterial({
          color: '#09090b',
          roughness: 0.92,
          metalness: 0.04,
        });

    const edgeMat = new THREE.LineBasicMaterial({
      color: '#6ee7b7',
      transparent: true,
      opacity: 0.48,
      depthWrite: false,
    });

    const finishMesh = (mesh: THREE.Mesh, cast = true) => {
      if (isGhost) {
        addGhostOutline(mesh, edgeMat);
      } else {
        mesh.castShadow = cast;
        mesh.receiveShadow = true;
      }
      return mesh;
    };

    const basePlate = finishMesh(
      new THREE.Mesh(new THREE.CylinderGeometry(0.046, 0.052, 0.015, 36), bracketMat)
    );
    basePlate.position.y = 0.0075;
    root.add(basePlate);

    const baseBearing = finishMesh(
      new THREE.Mesh(new THREE.TorusGeometry(0.041, 0.0024, 12, 36), bearingMat),
      false
    );
    baseBearing.rotation.x = Math.PI / 2;
    baseBearing.position.y = 0.0155;
    root.add(baseBearing);

    if (!isGhost) {
      const boltGeo = new THREE.CylinderGeometry(0.0022, 0.0022, 0.003, 10);
      for (let i = 0; i < 4; i++) {
        const angle = (i * Math.PI) / 2 + Math.PI / 4;
        const bolt = new THREE.Mesh(boltGeo, bearingMat);
        bolt.position.set(Math.cos(angle) * 0.043, 0.015, Math.sin(angle) * 0.043);
        root.add(bolt);
      }
    }

    const panGroup = new THREE.Group();
    root.add(panGroup);

    const turret = finishMesh(
      new THREE.Mesh(
        new THREE.CylinderGeometry(0.031, 0.036, baseHeight - 0.016, 32),
        printedMat
      )
    );
    turret.position.y = 0.015 + (baseHeight - 0.016) * 0.5;
    panGroup.add(turret);

    const panServo = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.038, 0.032, 0.044, 3, 0.0035), servoMat)
    );
    panServo.position.set(0, baseHeight - 0.012, 0);
    panGroup.add(panServo);

    const liftGroup = new THREE.Group();
    liftGroup.position.set(0, baseHeight, 0);
    panGroup.add(liftGroup);

    const shoulderHub = finishMesh(
      new THREE.Mesh(new THREE.CylinderGeometry(0.019, 0.019, 0.044, 24), bracketMat)
    );
    shoulderHub.rotation.z = Math.PI / 2;
    liftGroup.add(shoulderHub);

    const shoulderRingL = finishMesh(
      new THREE.Mesh(new THREE.CylinderGeometry(0.012, 0.012, 0.048, 20), bearingMat),
      false
    );
    shoulderRingL.rotation.z = Math.PI / 2;
    liftGroup.add(shoulderRingL);

    const upperArmGeo = createBeveledLinkGeometry(0.023, upperArmLength - 0.008, 0.026);
    const upperArm = finishMesh(new THREE.Mesh(upperArmGeo, printedMat));
    upperArm.position.y = upperArmLength * 0.5;
    liftGroup.add(upperArm);

    const upperSpine = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.009, upperArmLength * 0.62, 0.03, 2, 0.002), bracketMat)
    );
    upperSpine.position.y = upperArmLength * 0.5;
    liftGroup.add(upperSpine);

    const elbowGroup = new THREE.Group();
    elbowGroup.position.set(0, upperArmLength, 0);
    liftGroup.add(elbowGroup);

    const elbowServo = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.036, 0.032, 0.034, 3, 0.0035), servoMat)
    );
    elbowGroup.add(elbowServo);

    const elbowPin = finishMesh(
      new THREE.Mesh(new THREE.CylinderGeometry(0.011, 0.011, 0.04, 20), bearingMat),
      false
    );
    elbowPin.rotation.z = Math.PI / 2;
    elbowGroup.add(elbowPin);

    const forearmGeo = createBeveledLinkGeometry(0.019, forearmLength - 0.008, 0.022);
    const forearm = finishMesh(new THREE.Mesh(forearmGeo, printedMat));
    forearm.position.y = forearmLength * 0.5;
    elbowGroup.add(forearm);

    const forearmRib = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.023, forearmLength * 0.54, 0.009, 2, 0.002), bracketMat)
    );
    forearmRib.position.y = forearmLength * 0.48;
    elbowGroup.add(forearmRib);

    const wristGroup = new THREE.Group();
    wristGroup.position.set(0, forearmLength, 0);
    elbowGroup.add(wristGroup);

    const wristServo = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.029, 0.028, 0.029, 3, 0.003), servoMat)
    );
    wristGroup.add(wristServo);

    const wristCollar = finishMesh(
      new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.016, 0.008, 24), bearingMat),
      false
    );
    wristCollar.position.y = 0.018;
    wristGroup.add(wristCollar);

    const rollGroup = new THREE.Group();
    rollGroup.position.set(0, palmOffset, 0);
    wristGroup.add(rollGroup);

    const palm = finishMesh(
      new THREE.Mesh(new RoundedBoxGeometry(0.072, 0.017, 0.023, 3, 0.003), bracketMat)
    );
    palm.position.y = 0.0085;
    rollGroup.add(palm);

    if (!isGhost) {
      const camHousing = new THREE.Mesh(
        new RoundedBoxGeometry(0.018, 0.012, 0.014, 2, 0.002),
        servoMat
      );
      camHousing.position.set(0, 0.011, -0.016);
      camHousing.castShadow = true;
      rollGroup.add(camHousing);

      const camLens = new THREE.Mesh(
        new THREE.CylinderGeometry(0.0046, 0.0046, 0.004, 16),
        new THREE.MeshPhysicalMaterial({
          color: '#09090b',
          roughness: 0.08,
          metalness: 0.2,
          clearcoat: 1,
        })
      );
      camLens.position.set(0, 0.018, -0.016);
      rollGroup.add(camLens);
    }

    const createJaw = (sideSign: -1 | 1): THREE.Group => {
      const jawGrp = new THREE.Group();
      const body = finishMesh(
        new THREE.Mesh(
          new RoundedBoxGeometry(jawThickness, jawLength, jawDepth, 2, 0.0014),
          printedMat
        )
      );
      jawGrp.add(body);

      const pad = finishMesh(
        new THREE.Mesh(
          new RoundedBoxGeometry(0.0022, jawLength * 0.56, jawDepth * 0.88, 1, 0.0006),
          rubberMat
        ),
        false
      );
      pad.position.set(-sideSign * (jawThickness * 0.5 - 0.0005), jawLength * 0.17, 0);
      jawGrp.add(pad);
      return jawGrp;
    };

    const leftJaw = createJaw(-1);
    leftJaw.position.set(-0.018, jawCenterLocalY, 0);
    rollGroup.add(leftJaw);

    const rightJaw = createJaw(1);
    rightJaw.position.set(0.018, jawCenterLocalY, 0);
    rollGroup.add(rightJaw);

    return {
      root,
      panGroup,
      liftGroup,
      elbowGroup,
      wristGroup,
      rollGroup,
      leftJaw,
      rightJaw,
    };
  }

  private applyPoseToArm(arm: ArmJointNodes, joints: number[], jawHalfGap?: number): void {
    const [pan, lift, elbow, wrist, roll, gripper] = joints;
    arm.panGroup.rotation.y = pan;
    arm.liftGroup.rotation.x = lift;
    arm.elbowGroup.rotation.x = elbow;
    arm.wristGroup.rotation.x = wrist;
    arm.rollGroup.rotation.y = roll;

    const offset = jawHalfGap ?? computeJawHalfGap(gripper);
    arm.leftJaw.position.x = -offset;
    arm.rightJaw.position.x = offset;
  }

  private applyArenaLayout(animateCamera: boolean): void {
    if (this.arenaMode === 'compare') {
      this.secondaryBench.root.visible = true;
      this.secondaryBench.root.position.set(-COMPARE_BENCH_OFFSET, 0, 0);
      this.primaryBench.root.visible = true;
      this.primaryBench.root.position.set(COMPARE_BENCH_OFFSET, 0, 0);
      this.primaryBench.labelMesh.visible = true;
      this.secondaryBench.labelMesh.visible = true;
      this.cameraTargetPos.set(0.0, 0.62, 1.06);
      this.controlsTargetPos.set(0.0, 0.03, 0.135);
    } else {
      this.secondaryBench.root.visible = false;
      this.primaryBench.root.visible = true;
      this.primaryBench.root.position.set(0, 0, 0);
      this.primaryBench.labelMesh.visible = false;
      this.secondaryBench.labelMesh.visible = false;
      this.cameraTargetPos.set(0.36, 0.45, 0.74);
      this.controlsTargetPos.set(0.0, 0.044, 0.13);
    }

    if (animateCamera) {
      this.cameraLerpActive = true;
    } else {
      this.cameraLerpActive = false;
      this.mainCamera.position.copy(this.cameraTargetPos);
      this.controls.target.copy(this.controlsTargetPos);
      this.controls.update();
    }
  }

  setArenaMode(mode: ArenaMode): void {
    if (this.arenaMode === mode) {
      return;
    }
    this.arenaMode = mode;
    this.applyArenaLayout(true);
  }

  getArenaMode(): ArenaMode {
    return this.arenaMode;
  }

  setCompareLabels(leftLabel: string, rightLabel: string): void {
    drawBenchPlaqueTexture(this.secondaryBench.labelCanvas, leftLabel, false);
    this.secondaryBench.labelTexture.needsUpdate = true;
    drawBenchPlaqueTexture(this.primaryBench.labelCanvas, rightLabel, true);
    this.primaryBench.labelTexture.needsUpdate = true;
  }

  private resolveBenchRig(bench: ViewportBenchSide = 'primary'): BenchRig {
    return bench === 'secondary' || bench === 'left' ? this.secondaryBench : this.primaryBench;
  }

  snapBenchInterpolation(bench?: ViewportBenchSide): void {
    if (!bench || bench === 'primary') {
      this.primaryBench.interp.snapNext = true;
    }
    if (!bench || bench === 'secondary' || bench === 'left') {
      this.secondaryBench.interp.snapNext = true;
    }
  }

  setOverlayOptions(options: Partial<ViewportOverlayOptions>): void {
    this.overlayOptions = { ...this.overlayOptions, ...options };
    this.updateBenchOverlays(this.primaryBench);
    this.updateBenchOverlays(this.secondaryBench);
  }

  setOverlayData(data: ViewportOverlayData, bench: ViewportBenchSide = 'primary'): void {
    const rig = this.resolveBenchRig(bench);
    rig.overlayData = data;
    this.updateBenchOverlays(rig);
  }

  clearOverlays(bench?: ViewportBenchSide): void {
    if (!bench || bench === 'primary') {
      this.primaryBench.overlayData = {};
      this.updateBenchOverlays(this.primaryBench);
    }
    if (!bench || bench === 'secondary' || bench === 'left') {
      this.secondaryBench.overlayData = {};
      this.updateBenchOverlays(this.secondaryBench);
    }
  }

  private updateBenchOverlays(rig: BenchRig): void {
    const { predictedFutureJoints, cemCandidateSequences, energyGrid } = rig.overlayData;

    const ghostChanged =
      predictedFutureJoints !== rig.lastFutureJoints ||
      cemCandidateSequences !== rig.lastCemSequences ||
      this.overlayOptions.showGhostArm !== rig.lastShowGhostArm;

    if (ghostChanged) {
      rig.lastFutureJoints = predictedFutureJoints;
      rig.lastCemSequences = cemCandidateSequences;
      rig.lastShowGhostArm = this.overlayOptions.showGhostArm;

      if (
        this.overlayOptions.showGhostArm &&
        predictedFutureJoints &&
        predictedFutureJoints.length > 0
      ) {
        const targetPose = predictedFutureJoints[predictedFutureJoints.length - 1];
        this.applyPoseToArm(rig.ghostArm, targetPose);
        rig.ghostArm.root.visible = true;
      } else {
        rig.ghostArm.root.visible = false;
      }

      while (rig.trajectoryGroup.children.length > 0) {
        const child = rig.trajectoryGroup.children[0];
        rig.trajectoryGroup.remove(child);
        if (child instanceof THREE.Mesh || child instanceof THREE.Line) {
          child.geometry.dispose();
          (child.material as THREE.Material).dispose();
        }
      }

      if (this.overlayOptions.showGhostArm && predictedFutureJoints && predictedFutureJoints.length >= 2) {
        const pts = predictedFutureJoints.map((j) => {
          const tip = computeForwardKinematics(j).tip;
          return new THREE.Vector3(tip.x, Math.max(0.006, tip.y), tip.z);
        });

        const curve = new THREE.CatmullRomCurve3(pts);
        const tubeGeo = new THREE.TubeGeometry(curve, 24, 0.0021, 8, false);
        const tubeMat = new THREE.MeshBasicMaterial({
          color: '#6ee7b7',
          transparent: true,
          opacity: 0.72,
          depthWrite: false,
        });
        rig.trajectoryGroup.add(new THREE.Mesh(tubeGeo, tubeMat));

        const endBead = new THREE.Mesh(
          new THREE.SphereGeometry(0.0046, 12, 12),
          new THREE.MeshBasicMaterial({
            color: '#ecfdf5',
            transparent: true,
            opacity: 0.9,
            depthWrite: false,
          })
        );
        endBead.position.copy(pts[pts.length - 1]);
        rig.trajectoryGroup.add(endBead);
      }

      if (this.overlayOptions.showGhostArm && cemCandidateSequences && cemCandidateSequences.length > 0) {
        const limit = Math.min(12, cemCandidateSequences.length);
        for (let c = 0; c < limit; c++) {
          const seq = cemCandidateSequences[c];
          if (!seq || seq.length < 2) {
            continue;
          }
          const pts = seq.map((j) => {
            const tip = computeForwardKinematics(j).tip;
            return new THREE.Vector3(tip.x, Math.max(0.005, tip.y), tip.z);
          });
          const geo = new THREE.BufferGeometry().setFromPoints(pts);
          const mat = new THREE.LineBasicMaterial({
            color: '#e4e4e7',
            transparent: true,
            opacity: 0.24,
            depthWrite: false,
          });
          rig.trajectoryGroup.add(new THREE.Line(geo, mat));
        }
      }
    }

    if (this.overlayOptions.showEnergyHeatmap && energyGrid && energyGrid.length > 0) {
      if (energyGrid !== rig.lastPaintedEnergyGrid) {
        this.paintEnergyHeatmap(rig, energyGrid);
        rig.lastPaintedEnergyGrid = energyGrid;
      }
      rig.energyMesh.visible = true;
    } else {
      rig.energyMesh.visible = false;
      if (!energyGrid || energyGrid.length === 0) {
        rig.lastPaintedEnergyGrid = undefined;
      }
    }
  }

  private paintEnergyHeatmap(rig: BenchRig, samples: EnergyGridSample[]): void {
    const w = rig.energyCanvas.width;
    const h = rig.energyCanvas.height;
    const img = rig.energyCtx.createImageData(w, h);
    const data = img.data;

    let minE = Infinity;
    let maxE = -Infinity;
    for (const s of samples) {
      if (s.energy < minE) minE = s.energy;
      if (s.energy > maxE) maxE = s.energy;
    }
    const span = Math.max(1e-5, maxE - minE);
    const invTwoSigmaSq = 1 / (2 * 0.052 * 0.052);

    for (let py = 0; py < h; py++) {
      const wz = HEATMAP_Z_MIN + (py / (h - 1)) * (HEATMAP_Z_MAX - HEATMAP_Z_MIN);
      const nz = (py / (h - 1)) * 2 - 1;
      for (let px = 0; px < w; px++) {
        const wx = HEATMAP_X_MIN + (px / (w - 1)) * (HEATMAP_X_MAX - HEATMAP_X_MIN);
        const nx = (px / (w - 1)) * 2 - 1;
        const radial = Math.hypot(nx, nz);
        const edgeT = Math.max(0, Math.min(1, (1.0 - radial) / 0.34));
        const edgeFade = edgeT * edgeT * (3 - 2 * edgeT);

        let wSum = 0;
        let eSum = 0;
        for (let i = 0; i < samples.length; i++) {
          const dx = wx - samples[i].x;
          const dz = wz - samples[i].z;
          const weight = Math.exp(-(dx * dx + dz * dz) * invTwoSigmaSq);
          wSum += weight;
          eSum += weight * samples[i].energy;
        }
        const avgE = wSum > 1e-8 ? eSum / wSum : maxE;
        const eNorm = Math.max(0, Math.min(1, (avgE - minE) / span));
        const basin = 1 - eNorm;

        const c1 = Math.exp(-Math.pow((basin - 0.48) / 0.015, 2)) * 0.65;
        const c2 = Math.exp(-Math.pow((basin - 0.68) / 0.015, 2)) * 0.85;
        const c3 = Math.exp(-Math.pow((basin - 0.84) / 0.014, 2));
        const contour = Math.max(c1, c2, c3);

        const core = Math.max(0, (basin - 0.72) / 0.28);
        const r = Math.round(52 + core * 195 + contour * 78);
        const g = Math.round(211 + core * 44 + contour * 34);
        const b = Math.round(153 + core * 95 + contour * 52);

        const baseAlpha = Math.pow(basin, 1.95) * 0.58;
        const contourAlpha = contour * Math.max(0, Math.min(1, (basin - 0.32) / 0.2)) * 0.28;
        const alpha = Math.min(0.86, (baseAlpha + contourAlpha) * edgeFade);

        const idx = (py * w + px) * 4;
        data[idx] = Math.min(255, r);
        data[idx + 1] = Math.min(255, g);
        data[idx + 2] = Math.min(255, b);
        data[idx + 3] = Math.round(alpha * 255);
      }
    }

    rig.energyCtx.putImageData(img, 0, 0);
    rig.energyTexture.needsUpdate = true;
  }

  private syncBenchObjectsAndZones(
    rig: BenchRig,
    objects: SceneObjectState[],
    zones: GoalZone[],
    grabbedUserId: string | null,
    interpolate: boolean,
    dtSec: number,
    snap: boolean
  ): void {
    const activeIds = new Set(objects.map((o) => o.id));
    for (const [id, mesh] of rig.objectMeshes.entries()) {
      if (!activeIds.has(id)) {
        rig.root.remove(mesh);
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
        rig.objectMeshes.delete(id);
        rig.interp.objectPositions.delete(id);
        rig.interp.objectQuaternions.delete(id);
      }
    }

    const baseAlpha = interpolate ? 1 - Math.exp(-dtSec * 22) : 1;
    const dragAlpha = interpolate ? 1 - Math.exp(-dtSec * 44) : 1;
    let showHover = false;

    for (const obj of objects) {
      const signature = `${obj.shape}:${obj.size.toFixed(4)}:${obj.color}`;
      let mesh = rig.objectMeshes.get(obj.id);
      if (mesh && mesh.userData.signature !== signature) {
        rig.root.remove(mesh);
        mesh.geometry.dispose();
        (mesh.material as THREE.Material).dispose();
        rig.objectMeshes.delete(obj.id);
        mesh = undefined;
      }
      if (!mesh) {
        const halfH = getObjectHalfHeight(obj.shape, obj.size);
        const geo =
          obj.shape === 'cylinder'
            ? new THREE.CylinderGeometry(obj.size * 0.54, obj.size * 0.54, halfH * 2, 32)
            : new RoundedBoxGeometry(obj.size, obj.size, obj.size, 3, 0.003);

        const mat = new THREE.MeshPhysicalMaterial({
          color: obj.color,
          roughness: 0.28,
          metalness: 0.06,
          clearcoat: 0.35,
          clearcoatRoughness: 0.22,
        });
        mesh = new THREE.Mesh(geo, mat);
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        mesh.userData = { objectId: obj.id, bench: rig.side, signature };
        rig.root.add(mesh);
        rig.objectMeshes.set(obj.id, mesh);
      }

      const targetPos = new THREE.Vector3(obj.position.x, obj.position.y, obj.position.z);
      const targetQuat = new THREE.Quaternion(
        obj.quaternion.x,
        obj.quaternion.y,
        obj.quaternion.z,
        obj.quaternion.w
      ).normalize();

      const prevPos = rig.interp.objectPositions.get(obj.id);
      const prevQuat = rig.interp.objectQuaternions.get(obj.id);
      const isDragged =
        grabbedUserId === obj.id ||
        (this.draggingBench === rig.side && this.draggingObjectId === obj.id);

      if (!interpolate || snap || !prevPos || !prevQuat || prevPos.distanceTo(targetPos) > 0.095) {
        rig.interp.objectPositions.set(obj.id, targetPos.clone());
        rig.interp.objectQuaternions.set(obj.id, targetQuat.clone());
        mesh.position.copy(targetPos);
        mesh.quaternion.copy(targetQuat);
      } else {
        const alpha = isDragged ? dragAlpha : baseAlpha;
        prevPos.lerp(targetPos, alpha);
        prevQuat.slerp(targetQuat, alpha);
        mesh.position.copy(prevPos);
        mesh.quaternion.copy(prevQuat);
      }

      if (isDragged) {
        rig.hoverRing.position.set(mesh.position.x, 0.0024, mesh.position.z);
        rig.hoverRing.visible = true;
        showHover = true;
      }
    }

    if (!showHover && this.draggingBench !== rig.side) {
      rig.hoverRing.visible = false;
    }

    const activeZoneIds = new Set(zones.map((z) => z.id));
    for (const [id, grp] of rig.zoneMeshes.entries()) {
      if (!activeZoneIds.has(id)) {
        rig.root.remove(grp);
        rig.zoneMeshes.delete(id);
      }
    }

    for (const zone of zones) {
      const zoneSig = `${zone.radius.toFixed(4)}:${zone.color}`;
      let grp = rig.zoneMeshes.get(zone.id);
      if (grp && grp.userData.signature !== zoneSig) {
        rig.root.remove(grp);
        rig.zoneMeshes.delete(zone.id);
        grp = undefined;
      }
      if (!grp) {
        grp = new THREE.Group();
        grp.userData = { signature: zoneSig };
        const disc = new THREE.Mesh(
          new THREE.CylinderGeometry(zone.radius, zone.radius, 0.0018, 40),
          new THREE.MeshStandardMaterial({
            color: zone.color,
            roughness: 0.55,
            metalness: 0.1,
            transparent: true,
            opacity: 0.24,
          })
        );
        const outerRing = new THREE.Mesh(
          new THREE.RingGeometry(zone.radius - 0.0022, zone.radius, 48),
          new THREE.MeshBasicMaterial({
            color: zone.color,
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.88,
          })
        );
        outerRing.rotation.x = -Math.PI / 2;
        outerRing.position.y = 0.0014;

        const innerRing = new THREE.Mesh(
          new THREE.RingGeometry(zone.radius * 0.42 - 0.001, zone.radius * 0.42, 36),
          new THREE.MeshBasicMaterial({
            color: '#fafafa',
            side: THREE.DoubleSide,
            transparent: true,
            opacity: 0.28,
          })
        );
        innerRing.rotation.x = -Math.PI / 2;
        innerRing.position.y = 0.0015;

        grp.add(disc);
        grp.add(outerRing);
        grp.add(innerRing);
        rig.root.add(grp);
        rig.zoneMeshes.set(zone.id, grp);
      }
      grp.position.set(zone.position.x, zone.position.y, zone.position.z);
    }
  }

  private syncBenchWorld(rig: BenchRig, world: RapierPhysicsWorld): void {
    this.applyPoseToArm(rig.arm, world.joints, world.getEffectiveJawOffset());
    this.syncBenchObjectsAndZones(
      rig,
      world.getObjectStates(),
      world.zones,
      world.getGrabbedUserObjectId(),
      false,
      1 / 60,
      true
    );
  }

  private syncBenchStateInterpolated(
    rig: BenchRig,
    state: BenchState,
    nowMs: number,
    forceSnap: boolean
  ): void {
    const interp = rig.interp;
    const rawDtSec = interp.lastRenderMs > 0 ? (nowMs - interp.lastRenderMs) / 1000 : 1 / 60;
    const dtSec = Math.max(1 / 240, Math.min(0.08, rawDtSec));
    interp.lastRenderMs = nowMs;

    let maxJointJump = 0;
    for (let i = 0; i < 6; i++) {
      const target = state.joints[i] ?? 0;
      const cur = interp.joints[i] ?? target;
      maxJointJump = Math.max(maxJointJump, Math.abs(target - cur));
    }

    const snap = forceSnap || !interp.initialized || interp.snapNext || maxJointJump > 0.95;
    const jointAlpha = snap ? 1 : 1 - Math.exp(-dtSec * 24);

    for (let i = 0; i < 6; i++) {
      const target = state.joints[i] ?? 0;
      const cur = interp.joints[i] ?? target;
      interp.joints[i] = cur + (target - cur) * jointAlpha;
    }

    const targetGap = Number.isFinite(state.jawHalfGap)
      ? state.jawHalfGap
      : computeJawHalfGap(state.joints[5] ?? 0.95);
    interp.jawHalfGap = snap
      ? targetGap
      : interp.jawHalfGap + (targetGap - interp.jawHalfGap) * jointAlpha;

    interp.initialized = true;
    interp.snapNext = false;

    this.applyPoseToArm(rig.arm, interp.joints, interp.jawHalfGap);
    this.syncBenchObjectsAndZones(rig, state.objects, state.zones, null, true, dtSec, snap);
  }

  applyDomainRandomization(config: DomainRandomizationConfig): void {
    const benches = [this.primaryBench, this.secondaryBench];
    if (!config.enabled) {
      this.keyLight.intensity = 1.85;
      this.keyLight.position.set(0.42, 0.78, 0.46);
      this.fillLight.intensity = 0.55;
      for (const b of benches) {
        b.root.updateMatrixWorld(true);
        b.overheadCamera.position.set(0.0, 0.255, 0.222);
        b.overheadCamera.lookAt(b.root.position.x, 0.014, 0.165);
      }
      return;
    }

    const lj = config.lightingJitter;
    this.keyLight.intensity = 1.85 + (Math.random() * 2 - 1) * 0.42 * lj;
    this.keyLight.position.set(
      0.42 + (Math.random() * 2 - 1) * 0.26 * lj,
      0.78 + (Math.random() * 2 - 1) * 0.14 * lj,
      0.46 + (Math.random() * 2 - 1) * 0.26 * lj
    );
    this.fillLight.intensity = 0.55 + (Math.random() * 2 - 1) * 0.2 * lj;

    const cj = config.cameraJitter;
    for (const b of benches) {
      b.root.updateMatrixWorld(true);
      b.overheadCamera.position.set(
        (Math.random() * 2 - 1) * 0.014 * cj,
        0.255 + (Math.random() * 2 - 1) * 0.012 * cj,
        0.222 + (Math.random() * 2 - 1) * 0.012 * cj
      );
      b.overheadCamera.lookAt(b.root.position.x, 0.014, 0.165);
    }
  }

  private renderCameraToRgb(camera: THREE.PerspectiveCamera): Float32Array {
    this.renderer.setRenderTarget(this.obsRenderTarget);
    this.renderer.render(this.scene, camera);
    this.renderer.readRenderTargetPixels(
      this.obsRenderTarget,
      0,
      0,
      OBS_SIZE,
      OBS_SIZE,
      this.obsPixelBuffer
    );
    this.renderer.setRenderTarget(null);

    const out = new Float32Array(OBS_SIZE * OBS_SIZE * 3);
    for (let y = 0; y < OBS_SIZE; y++) {
      const srcY = OBS_SIZE - 1 - y;
      for (let x = 0; x < OBS_SIZE; x++) {
        const srcIdx = (srcY * OBS_SIZE + x) * 4;
        const dstIdx = (y * OBS_SIZE + x) * 3;
        out[dstIdx] = this.obsPixelBuffer[srcIdx] / 255;
        out[dstIdx + 1] = this.obsPixelBuffer[srcIdx + 1] / 255;
        out[dstIdx + 2] = this.obsPixelBuffer[srcIdx + 2] / 255;
      }
    }
    return out;
  }

  captureDualObservation(
    world: RapierPhysicsWorld,
    bench: ViewportBenchSide = 'primary'
  ): DualCameraObservation {
    const rig = this.resolveBenchRig(bench);
    const other = rig === this.secondaryBench ? this.primaryBench : this.secondaryBench;

    this.syncBenchWorld(rig, world);

    const prevRigVis = rig.root.visible;
    const prevOtherVis = other.root.visible;
    const prevGhostVis = rig.ghostArm.root.visible;
    const prevTrajVis = rig.trajectoryGroup.visible;
    const prevEnergyVis = rig.energyMesh.visible;
    const prevHoverVis = rig.hoverRing.visible;
    const prevLabelVis = rig.labelMesh.visible;

    rig.root.visible = true;
    other.root.visible = false;
    rig.ghostArm.root.visible = false;
    rig.trajectoryGroup.visible = false;
    rig.energyMesh.visible = false;
    rig.hoverRing.visible = false;
    rig.labelMesh.visible = false;

    rig.root.updateMatrixWorld(true);
    const overhead = this.renderCameraToRgb(rig.overheadCamera);
    const wrist = this.renderCameraToRgb(rig.wristCamera);

    rig.root.visible = prevRigVis;
    other.root.visible = prevOtherVis;
    rig.ghostArm.root.visible = prevGhostVis;
    rig.trajectoryGroup.visible = prevTrajVis;
    rig.energyMesh.visible = prevEnergyVis;
    rig.hoverRing.visible = prevHoverVis;
    rig.labelMesh.visible = prevLabelVis;

    return { overhead, wrist };
  }

  private stepCameraAndRender(): void {
    if (this.cameraLerpActive) {
      this.mainCamera.position.lerp(this.cameraTargetPos, 0.12);
      this.controls.target.lerp(this.controlsTargetPos, 0.12);
      if (
        this.mainCamera.position.distanceTo(this.cameraTargetPos) < 0.002 &&
        this.controls.target.distanceTo(this.controlsTargetPos) < 0.002
      ) {
        this.cameraLerpActive = false;
      }
    }
    this.controls.update();
    this.renderer.render(this.scene, this.mainCamera);
  }

  renderBenchStates(
    primary: BenchState,
    left?: BenchState,
    primaryOverlay?: ViewportOverlayData,
    leftOverlay?: ViewportOverlayData,
    snap = false
  ): void {
    if (this.disposed) {
      return;
    }
    const nowMs = performance.now();
    this.syncBenchStateInterpolated(this.primaryBench, primary, nowMs, snap);
    if (primaryOverlay) {
      this.setOverlayData(primaryOverlay, 'primary');
    }
    if (left) {
      this.syncBenchStateInterpolated(this.secondaryBench, left, nowMs, snap);
      if (leftOverlay) {
        this.setOverlayData(leftOverlay, 'secondary');
      }
    }
    this.stepCameraAndRender();
  }

  renderSingle(world: RapierPhysicsWorld, overlay?: ViewportOverlayData): void {
    if (this.disposed) {
      return;
    }
    this.syncBenchWorld(this.primaryBench, world);
    if (overlay) {
      this.setOverlayData(overlay, 'primary');
    }
    this.stepCameraAndRender();
  }

  renderCompare(
    leftWorld: RapierPhysicsWorld,
    rightWorld: RapierPhysicsWorld,
    leftOverlay?: ViewportOverlayData,
    rightOverlay?: ViewportOverlayData
  ): void {
    if (this.disposed) {
      return;
    }
    this.syncBenchWorld(this.secondaryBench, leftWorld);
    this.syncBenchWorld(this.primaryBench, rightWorld);
    if (leftOverlay) {
      this.setOverlayData(leftOverlay, 'secondary');
    }
    if (rightOverlay) {
      this.setOverlayData(rightOverlay, 'primary');
    }
    this.stepCameraAndRender();
  }

  resetCamera(): void {
    this.applyArenaLayout(true);
  }

  private pointerToNdc(event: PointerEvent): THREE.Vector2 {
    const rect = this.renderer.domElement.getBoundingClientRect();
    return new THREE.Vector2(
      ((event.clientX - rect.left) / rect.width) * 2 - 1,
      -((event.clientY - rect.top) / rect.height) * 2 + 1
    );
  }

  private getInteractiveMeshes(): THREE.Mesh[] {
    const meshes: THREE.Mesh[] = [];
    if (this.primaryBench.root.visible) {
      for (const m of this.primaryBench.objectMeshes.values()) {
        meshes.push(m);
      }
    }
    if (this.secondaryBench.root.visible) {
      for (const m of this.secondaryBench.objectMeshes.values()) {
        meshes.push(m);
      }
    }
    return meshes;
  }

  private worldToBenchLocal(worldPt: THREE.Vector3, side: 'primary' | 'secondary'): Vec3 {
    const rig = side === 'secondary' ? this.secondaryBench : this.primaryBench;
    return {
      x: worldPt.x - rig.root.position.x,
      y: worldPt.y - rig.root.position.y,
      z: worldPt.z - rig.root.position.z,
    };
  }

  private handlePointerDown = (event: PointerEvent): void => {
    if (event.button !== 0) {
      return;
    }
    this.pointerDownPos = { x: event.clientX, y: event.clientY };
    this.raycaster.setFromCamera(this.pointerToNdc(event), this.mainCamera);
    const hits = this.raycaster.intersectObjects(this.getInteractiveMeshes(), false);

    if (hits.length > 0 && this.callbacks.onObjectGrabStart) {
      const hitMesh = hits[0].object;
      const objectId = String(hitMesh.userData.objectId ?? '');
      const bench = (hitMesh.userData.bench as 'primary' | 'secondary') ?? 'primary';
      if (objectId) {
        this.draggingObjectId = objectId;
        this.draggingBench = bench;
        this.controls.enabled = false;
        this.renderer.domElement.style.cursor = 'grabbing';
        this.renderer.domElement.setPointerCapture(event.pointerId);
        this.dragSamples = [];
        this.callbacks.onObjectGrabStart(objectId, bench);
        const pt = new THREE.Vector3();
        if (this.raycaster.ray.intersectPlane(this.dragPlane, pt)) {
          const local = this.worldToBenchLocal(pt, bench);
          this.dragSamples.push({ pos: local, timeMs: performance.now() });
          this.callbacks.onObjectGrabMove?.(local, bench);
        }
      }
    }
  };

  private handlePointerMove = (event: PointerEvent): void => {
    this.raycaster.setFromCamera(this.pointerToNdc(event), this.mainCamera);

    if (this.draggingObjectId && this.draggingBench) {
      const pt = new THREE.Vector3();
      if (this.raycaster.ray.intersectPlane(this.dragPlane, pt)) {
        const local = this.worldToBenchLocal(pt, this.draggingBench);
        const now = performance.now();
        this.dragSamples.push({ pos: local, timeMs: now });
        while (this.dragSamples.length > 6 && now - this.dragSamples[0].timeMs > 90) {
          this.dragSamples.shift();
        }
        this.callbacks.onObjectGrabMove?.(local, this.draggingBench);
      }
      return;
    }

    const hits = this.raycaster.intersectObjects(this.getInteractiveMeshes(), false);
    this.renderer.domElement.style.cursor = hits.length > 0 ? 'grab' : 'default';
  };

  private handlePointerUp = (event: PointerEvent): void => {
    if (this.draggingObjectId && this.draggingBench) {
      const bench = this.draggingBench;
      this.draggingObjectId = null;
      this.draggingBench = null;
      this.controls.enabled = true;
      this.renderer.domElement.style.cursor = 'default';
      if (this.renderer.domElement.hasPointerCapture(event.pointerId)) {
        this.renderer.domElement.releasePointerCapture(event.pointerId);
      }

      let throwVel: Vec3 = { x: 0, y: 0, z: 0 };
      const lastPoint =
        this.dragSamples.length > 0
          ? this.dragSamples[this.dragSamples.length - 1].pos
          : undefined;
      if (this.dragSamples.length >= 2) {
        const first = this.dragSamples[0];
        const last = this.dragSamples[this.dragSamples.length - 1];
        const dtSec = Math.max(0.016, (last.timeMs - first.timeMs) / 1000);
        throwVel = {
          x: (last.pos.x - first.pos.x) / dtSec,
          y: 0.14,
          z: (last.pos.z - first.pos.z) / dtSec,
        };
      }
      this.dragSamples = [];
      this.callbacks.onObjectGrabEnd?.(throwVel, bench, lastPoint);
      return;
    }

    if (!this.callbacks.onTableClick) {
      return;
    }
    const moved = Math.hypot(
      event.clientX - this.pointerDownPos.x,
      event.clientY - this.pointerDownPos.y
    );
    if (moved > 5) {
      return;
    }

    this.raycaster.setFromCamera(this.pointerToNdc(event), this.mainCamera);
    const hit = new THREE.Vector3();
    if (this.raycaster.ray.intersectPlane(this.tablePlane, hit)) {
      const bench: 'primary' | 'secondary' =
        this.arenaMode === 'compare' && hit.x < 0 ? 'secondary' : 'primary';
      const local = this.worldToBenchLocal(hit, bench);
      if (local.x >= -0.14 && local.x <= 0.14 && local.z >= 0.1 && local.z <= 0.235) {
        this.callbacks.onTableClick({ x: local.x, y: 0.001, z: local.z }, bench);
      }
    }
  };

  private handleResize(): void {
    if (this.disposed) {
      return;
    }
    const width = Math.max(100, this.container.clientWidth);
    const height = Math.max(100, this.container.clientHeight);
    this.mainCamera.aspect = width / height;
    this.mainCamera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
  }

  dispose(): void {
    if (this.disposed) {
      return;
    }
    this.disposed = true;
    this.resizeObserver.disconnect();
    const dom = this.renderer.domElement;
    dom.removeEventListener('pointerdown', this.handlePointerDown);
    dom.removeEventListener('pointermove', this.handlePointerMove);
    dom.removeEventListener('pointerup', this.handlePointerUp);
    dom.removeEventListener('pointercancel', this.handlePointerUp);
    this.controls.dispose();
    this.obsRenderTarget.dispose();
    this.envRenderTarget.dispose();
    this.benchMatTexture.dispose();
    this.primaryBench.energyTexture.dispose();
    this.primaryBench.labelTexture.dispose();
    this.secondaryBench.energyTexture.dispose();
    this.secondaryBench.labelTexture.dispose();
    this.renderer.dispose();
  }
}

export function drawRgbFrameToCanvas(
  frame: Float32Array,
  canvas: HTMLCanvasElement | null,
  size = OBS_SIZE
): void {
  if (!canvas) {
    return;
  }
  if (canvas.width !== size || canvas.height !== size) {
    canvas.width = size;
    canvas.height = size;
  }
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    return;
  }
  const imageData = ctx.createImageData(size, size);
  const pixelCount = size * size;
  for (let i = 0; i < pixelCount; i++) {
    imageData.data[i * 4] = Math.max(0, Math.min(255, Math.round((frame[i * 3] ?? 0) * 255)));
    imageData.data[i * 4 + 1] = Math.max(
      0,
      Math.min(255, Math.round((frame[i * 3 + 1] ?? 0) * 255))
    );
    imageData.data[i * 4 + 2] = Math.max(
      0,
      Math.min(255, Math.round((frame[i * 3 + 2] ?? 0) * 255))
    );
    imageData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imageData, 0, 0);
}
