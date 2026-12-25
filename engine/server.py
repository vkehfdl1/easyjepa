from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
import pathlib
import sys
from typing import AsyncGenerator, Dict, List, Literal, Optional

ROOT_DIR = str(pathlib.Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import mujoco
import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from engine.intact_jepa import (
    ACTION_CHUNK_SIZE,
    ControlMode,
    IntactJepaPyTorchEngine,
    LATENT_DIM,
    RegularizerMode,
    select_device,
)
from engine.mujoco_env import (
    JOINT_COUNT,
    MuJoCoSO101Env,
    OBS_SIZE,
    SO101_JOINT_NAMES,
    SO101_LIMITS,
    SharedMuJoCoRenderer,
    TaskKind,
    _xml_path,
    collect_expert_episode,
    rgb_array_to_png_data_url,
)
from engine.train_checkpoints import evaluate_policy_in_mujoco

ArenaMode = Literal["single", "compare"]
BenchId = Literal["primary", "left"]

CHECKPOINT_DIR = pathlib.Path(__file__).resolve().parent / "checkpoints"


class Vec3Payload(BaseModel):
    x: float
    y: float
    z: float


class SceneInitRequest(BaseModel):
    taskKind: TaskKind = "pick_place"
    goalText: Optional[str] = None
    arenaMode: ArenaMode = "single"
    randomize: bool = False
    jitterScale: float = 0.85


class SceneResetRequest(BaseModel):
    randomize: bool = True
    jitterScale: float = 0.85
    identicalCompare: bool = True


class SceneGoalRequest(BaseModel):
    x: float
    z: float
    bench: Optional[BenchId] = None


class SceneObjectRequest(BaseModel):
    objectId: str
    position: Vec3Payload
    velocity: Optional[Vec3Payload] = None
    grabbed: bool = False
    bench: Optional[BenchId] = "primary"


class PolicyLoadRequest(BaseModel):
    taskKind: TaskKind = "pick_place"
    regularizer: RegularizerMode = "sadl"
    bench: BenchId = "primary"


class PolicyStepRequest(BaseModel):
    controlMode: ControlMode = "intact"
    includeEnergyGrid: bool = True
    includeVision: bool = False
    bench: Literal["primary", "left", "both"] = "primary"


class TrainStartRequest(BaseModel):
    taskKind: TaskKind = "pick_place"
    regularizer: RegularizerMode = "sadl"
    numDemos: int = Field(default=64, ge=8, le=300)
    epochs: int = Field(default=32, ge=6, le=120)
    compareVanilla: bool = False


class DaggerRequest(BaseModel):
    epochs: int = Field(default=16, ge=4, le=60)


def format_sse(event: str, data: Dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


class StudioEngineState:
    def __init__(self) -> None:
        self.device = select_device()
        self.shared_model = mujoco.MjModel.from_xml_path(_xml_path())
        self.shared_renderer = SharedMuJoCoRenderer(self.shared_model, OBS_SIZE)
        self.primary_env = MuJoCoSO101Env(
            "pick_place",
            shared_model=self.shared_model,
            shared_renderer=self.shared_renderer,
            seed=42,
        )
        self.left_env = MuJoCoSO101Env(
            "pick_place",
            shared_model=self.shared_model,
            shared_renderer=self.shared_renderer,
            seed=42,
        )
        self.demo_env = MuJoCoSO101Env(
            "pick_place",
            shared_model=self.shared_model,
            shared_renderer=self.shared_renderer,
            seed=777,
        )

        self.primary_engine = IntactJepaPyTorchEngine("sadl", device=self.device)
        self.left_engine = IntactJepaPyTorchEngine("vanilla", device=self.device)

        self.active_task: TaskKind = "pick_place"
        self.arena_mode: ArenaMode = "single"
        self.primary_prev_action = self.primary_env.get_joints()
        self.left_prev_action = self.left_env.get_joints()

        self.primary_goal_cache: Optional[tuple] = None
        self.left_goal_cache: Optional[tuple] = None
        self.stop_training_flag = False
        self.cached_demos: Dict[TaskKind, List[Dict[str, object]]] = {}

        self.try_load_checkpoint("pick_place", "sadl", "primary")
        self.try_load_checkpoint("pick_place", "vanilla", "left")
        self.refresh_goal_caches()

    def available_checkpoints(self) -> List[str]:
        if not CHECKPOINT_DIR.exists():
            return []
        return sorted(p.stem for p in CHECKPOINT_DIR.glob("*.pt"))

    def checkpoint_path(self, task_kind: TaskKind, regularizer: RegularizerMode) -> pathlib.Path:
        return CHECKPOINT_DIR / f"{task_kind}_{regularizer}.pt"

    def try_load_checkpoint(
        self, task_kind: TaskKind, regularizer: RegularizerMode, bench: BenchId
    ) -> bool:
        path = self.checkpoint_path(task_kind, regularizer)
        if not path.exists():
            return False
        engine = self.primary_engine if bench == "primary" else self.left_engine
        engine.load_checkpoint(path)
        return True

    def refresh_goal_caches(self) -> None:
        self.primary_goal_cache = self.primary_env.render_goal_observation()
        if self.arena_mode == "compare":
            self.left_goal_cache = self.left_env.render_goal_observation()
        else:
            self.left_goal_cache = None

    def get_arena_state_payload(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "taskKind": self.active_task,
            "goalText": self.primary_env.goal_text,
            "arenaMode": self.arena_mode,
            "primary": self.primary_env.get_bench_state(),
            "primarySummary": self.primary_engine.get_summary(),
        }
        if self.arena_mode == "compare":
            payload["left"] = self.left_env.get_bench_state()
            payload["leftSummary"] = self.left_engine.get_summary()
        return payload

    def step_bench(
        self,
        bench: BenchId,
        control_mode: ControlMode,
        include_energy_grid: bool,
        include_vision: bool,
    ) -> Dict[str, object]:
        env = self.primary_env if bench == "primary" else self.left_env
        engine = self.primary_engine if bench == "primary" else self.left_engine
        goal_cache = self.primary_goal_cache if bench == "primary" else self.left_goal_cache
        if goal_cache is None:
            goal_cache = env.render_goal_observation()
            if bench == "primary":
                self.primary_goal_cache = goal_cache
            else:
                self.left_goal_cache = goal_cache

        prev_action = self.primary_prev_action if bench == "primary" else self.left_prev_action
        goal_over, goal_wrist, goal_state = goal_cache
        ov, wr = env.render_dual_cameras()
        cur_q = env.get_joints()

        pred = engine.predict_step(
            overhead_u8=ov,
            wrist_u8=wr,
            state_rad=cur_q,
            goal_overhead_u8=goal_over,
            goal_wrist_u8=goal_wrist,
            goal_state_rad=goal_state,
            prev_action_rad=prev_action,
            control_mode=control_mode,
            include_energy_grid=include_energy_grid,
            include_vision=include_vision,
            use_temporal_ensemble=(control_mode == "intact"),
        )
        act = np.asarray(pred["action"], dtype=np.float32)
        env.step_action(act)
        if bench == "primary":
            self.primary_prev_action = act
        else:
            self.left_prev_action = act

        bench_state = env.get_bench_state()
        step_payload: Dict[str, object] = {
            "bench": bench_state,
            "latencyMs": pred["latencyMs"],
            "latentDistance": pred["latentDistance"],
            "predictedFutureJoints": pred["predictedFutureJoints"],
        }
        if pred["cemCandidateSequences"] is not None:
            step_payload["cemCandidateSequences"] = pred["cemCandidateSequences"]
        if pred["energyGrid"] is not None:
            step_payload["energyGrid"] = pred["energyGrid"]
        if include_vision:
            step_payload["overheadRgbB64"] = pred["overheadRgbB64"]
            step_payload["wristRgbB64"] = pred["wristRgbB64"]
            step_payload["imaginedRgbB64"] = pred["imaginedRgbB64"]
        return step_payload

    def snapshot_bench_as_step(self, bench: BenchId, include_vision: bool) -> Dict[str, object]:
        env = self.primary_env if bench == "primary" else self.left_env
        st = env.get_bench_state()
        out: Dict[str, object] = {
            "bench": st,
            "latencyMs": 0.0,
            "latentDistance": 0.0,
            "predictedFutureJoints": [],
        }
        if include_vision:
            ov, wr = env.render_dual_cameras()
            out["overheadRgbB64"] = rgb_array_to_png_data_url(ov)
            out["wristRgbB64"] = rgb_array_to_png_data_url(wr)
        return out


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    get_studio()
    yield


app = FastAPI(title="easyJEPA MuJoCo + PyTorch MPS Engine", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

studio: Optional[StudioEngineState] = None


def get_studio() -> StudioEngineState:
    global studio
    if studio is None:
        studio = StudioEngineState()
    return studio


@app.get("/health")
async def health() -> Dict[str, object]:
    st = get_studio()
    return {
        "ok": True,
        "device": str(st.device),
        "physics": "mujoco",
        "mujocoVersion": mujoco.__version__,
        "torchVersion": torch.__version__,
        "checkpoints": st.available_checkpoints(),
        "activeTask": st.active_task,
        "arenaMode": st.arena_mode,
    }


@app.post("/scene/init")
async def scene_init(req: SceneInitRequest) -> Dict[str, object]:
    st = get_studio()
    st.active_task = req.taskKind
    st.arena_mode = req.arenaMode

    min_off = 0.025 if (req.arenaMode == "compare" and req.taskKind == "pick_place" and req.randomize) else 0.0
    st.primary_env.set_task(req.taskKind, goal_text=req.goalText, randomize=False)
    if req.randomize:
        st.primary_env.reset(randomize=True, jitter_scale=req.jitterScale, min_target_offset=min_off)
    st.primary_prev_action = st.primary_env.get_joints()
    st.primary_engine.reset_rollout_state()

    if req.arenaMode == "compare":
        st.left_env.copy_state_from(st.primary_env)
        st.left_prev_action = st.left_env.get_joints()
        st.left_engine.reset_rollout_state()
        st.try_load_checkpoint(req.taskKind, "sadl", "primary")
        if not st.try_load_checkpoint(req.taskKind, "vanilla", "left"):
            st.try_load_checkpoint("pick_place", "vanilla", "left")
    else:
        desired_reg = st.primary_engine.regularizer
        if not st.try_load_checkpoint(req.taskKind, desired_reg, "primary"):
            st.try_load_checkpoint(req.taskKind, "sadl", "primary")

    st.refresh_goal_caches()
    return {"state": st.get_arena_state_payload()}


@app.post("/scene/reset")
async def scene_reset(req: SceneResetRequest) -> Dict[str, object]:
    st = get_studio()
    min_off = (
        0.026
        if (st.arena_mode == "compare" and st.active_task == "pick_place" and req.randomize)
        else 0.0
    )
    st.primary_env.reset(
        randomize=req.randomize,
        jitter_scale=req.jitterScale,
        min_target_offset=min_off,
    )
    st.primary_prev_action = st.primary_env.get_joints()
    st.primary_engine.reset_rollout_state()

    if st.arena_mode == "compare":
        if req.identicalCompare:
            st.left_env.copy_state_from(st.primary_env)
        else:
            st.left_env.reset(
                randomize=req.randomize,
                jitter_scale=req.jitterScale,
                min_target_offset=min_off,
            )
        st.left_prev_action = st.left_env.get_joints()
        st.left_engine.reset_rollout_state()

    st.refresh_goal_caches()
    return {"state": st.get_arena_state_payload()}


@app.post("/scene/goal")
async def scene_goal(req: SceneGoalRequest) -> Dict[str, object]:
    st = get_studio()
    if req.bench == "left" and st.arena_mode == "compare":
        st.left_env.set_goal_position(req.x, req.z)
        st.left_engine.reset_rollout_state()
    elif req.bench == "primary" or st.arena_mode == "single":
        st.primary_env.set_goal_position(req.x, req.z)
        st.primary_engine.reset_rollout_state()
    else:
        st.primary_env.set_goal_position(req.x, req.z)
        st.left_env.set_goal_position(req.x, req.z)
        st.primary_engine.reset_rollout_state()
        st.left_engine.reset_rollout_state()

    st.refresh_goal_caches()
    return {"state": st.get_arena_state_payload()}


@app.post("/scene/object")
async def scene_object(req: SceneObjectRequest) -> Dict[str, object]:
    st = get_studio()
    vx = req.velocity.x if req.velocity else 0.0
    vy = req.velocity.y if req.velocity else 0.0
    vz = req.velocity.z if req.velocity else 0.0
    bench = req.bench or "primary"
    env = st.left_env if (bench == "left" and st.arena_mode == "compare") else st.primary_env
    engine = st.left_engine if (bench == "left" and st.arena_mode == "compare") else st.primary_engine

    env.set_object_pose(
        req.objectId,
        req.position.x,
        req.position.y,
        req.position.z,
        vx=vx,
        vy=vy,
        vz=vz,
        grabbed=req.grabbed,
    )
    if not req.grabbed:
        env.step_idle()
        if req.objectId == env.config.destination_object_id:
            st.refresh_goal_caches()
    engine.reset_rollout_state()
    return {"state": st.get_arena_state_payload()}


@app.post("/policy/load")
async def policy_load(req: PolicyLoadRequest) -> Dict[str, object]:
    st = get_studio()
    engine = st.primary_engine if req.bench == "primary" else st.left_engine
    loaded = st.try_load_checkpoint(req.taskKind, req.regularizer, req.bench)
    if not loaded and req.bench == "left" and req.regularizer == "vanilla":
        loaded = st.try_load_checkpoint("pick_place", "vanilla", req.bench)
    if not loaded:
        engine.reset(req.regularizer)
    return {
        "loaded": loaded,
        "metrics": list(engine.metrics_history),
        "summary": engine.get_summary(),
    }


@app.post("/policy/step")
async def policy_step(req: PolicyStepRequest) -> Dict[str, object]:
    st = get_studio()
    if req.bench == "both" and st.arena_mode == "compare":
        primary_res = st.step_bench("primary", req.controlMode, req.includeEnergyGrid, req.includeVision)
        left_res = st.step_bench("left", req.controlMode, req.includeEnergyGrid, req.includeVision)
        return {"primary": primary_res, "left": left_res}
    if req.bench == "left" and st.arena_mode == "compare":
        left_res = st.step_bench("left", req.controlMode, req.includeEnergyGrid, req.includeVision)
        primary_snap = st.snapshot_bench_as_step("primary", False)
        return {"primary": primary_snap, "left": left_res}
    primary_res = st.step_bench("primary", req.controlMode, req.includeEnergyGrid, req.includeVision)
    return {"primary": primary_res}


@app.post("/train/stop")
async def train_stop() -> Dict[str, bool]:
    st = get_studio()
    st.stop_training_flag = True
    return {"stopped": True}


@app.post("/train/start")
async def train_start(req: TrainStartRequest) -> StreamingResponse:
    st = get_studio()
    st.stop_training_flag = False

    async def event_stream() -> AsyncGenerator[str, None]:
        st.active_task = req.taskKind
        st.demo_env.set_task(req.taskKind, randomize=False)
        demos: List[Dict[str, object]] = []
        attempts = 0
        max_attempts = int(req.numDemos * 1.4) + 8

        yield format_sse(
            "stage",
            {
                "stage": "collecting",
                "message": f"Collecting {req.numDemos} MuJoCo {req.taskKind} demonstrations...",
                "progress": 0.0,
                "current": 0,
                "total": req.numDemos,
            },
        )
        await asyncio.sleep(0)

        while len(demos) < req.numDemos and attempts < max_attempts and not st.stop_training_flag:
            idx = len(demos)
            jitter = 0.0 if idx == 0 else (0.35 if idx < 6 else 0.95)
            ep = collect_expert_episode(
                st.demo_env,
                randomize=(idx > 0),
                jitter_scale=jitter,
                capture_images=True,
            )
            attempts += 1
            if ep["success"] and len(ep["states"]) >= 8:
                demos.append(ep)
                if len(demos) % 4 == 0 or len(demos) == req.numDemos:
                    yield format_sse(
                        "stage",
                        {
                            "stage": "collecting",
                            "message": f"Collected {len(demos)}/{req.numDemos} MuJoCo demos",
                            "progress": round(len(demos) / float(req.numDemos), 3),
                            "current": len(demos),
                            "total": req.numDemos,
                        },
                    )
                    await asyncio.sleep(0)

        if st.stop_training_flag or not demos:
            yield format_sse(
                "done",
                {
                    "taskKind": req.taskKind,
                    "regularizer": req.regularizer,
                    "state": st.get_arena_state_payload(),
                    "primarySummary": st.primary_engine.get_summary(),
                    "stopped": True,
                },
            )
            return

        st.cached_demos[req.taskKind] = demos

        runs: List[tuple[BenchId, RegularizerMode]] = [("primary", req.regularizer)]
        if req.compareVanilla:
            st.arena_mode = "compare"
            runs = [("left", "vanilla"), ("primary", req.regularizer)]

        for bench_id, reg_mode in runs:
            if st.stop_training_flag:
                break
            engine = st.primary_engine if bench_id == "primary" else st.left_engine
            engine.reset(reg_mode)

            yield format_sse(
                "stage",
                {
                    "stage": "training",
                    "bench": bench_id,
                    "message": f"Training {reg_mode.upper()} INTACT-JEPA on PyTorch {str(st.device).upper()}...",
                    "progress": 0.0,
                    "current": 0,
                    "total": req.epochs,
                },
            )
            await asyncio.sleep(0)

            total_epochs = req.epochs
            stage1_ep = max(1, min(total_epochs - 1, int(round(total_epochs * 0.62))))
            packed = engine._pack_episodes(demos)
            pool = packed["sample_pool"]
            n_total = len(packed["states"])
            eff_batch = min(96, max(24, n_total))
            stage1_steps = max(6, min(24, int(np.ceil(n_total / float(eff_batch)))))
            stage2_steps = max(18, min(48, int(np.ceil(n_total / float(eff_batch))) * 2))

            all_params = (
                list(engine.encoder.parameters())
                + list(engine.projector.parameters())
                + list(engine.predictor.parameters())
                + list(engine.intact.parameters())
                + list(engine.decoder.parameters())
                + list(engine.joint_probe.parameters())
            )
            opt_s1 = torch.optim.AdamW(all_params, lr=1.8e-3, weight_decay=1e-4)
            rng = np.random.default_rng()

            for ep_num in range(1, stage1_ep + 1):
                if st.stop_training_flag:
                    break
                engine.encoder.train()
                engine.projector.train()
                engine.predictor.train()
                engine.intact.train()
                engine.decoder.train()
                engine.joint_probe.train()
                engine.target_encoder.eval()
                engine.target_projector.eval()

                with torch.no_grad():
                    gov = torch.from_numpy(packed["goal_overhead"]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    gwr = torch.from_numpy(packed["goal_wrist"]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    gst = torch.from_numpy(packed["goal_states"]).to(engine.device)
                    epoch_goal_z = engine.target_projector(
                        engine.target_encoder(gov, gwr, gst),
                        batch_norm_no_track=(len(gst) > 4),
                    )

                acc_tot = acc_fwd = acc_loc = acc_goal = acc_reg = 0.0
                for _ in range(stage1_steps):
                    idx = rng.choice(pool, size=eff_batch, replace=True)
                    idx1 = packed["next_idx"][idx]
                    idx2 = packed["next2_idx"][idx]
                    ov0 = torch.from_numpy(packed["overhead"][idx]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    wr0 = torch.from_numpy(packed["wrist"][idx]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    st0 = torch.from_numpy(packed["states"][idx]).to(engine.device)
                    ov1 = torch.from_numpy(packed["overhead"][idx1]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    wr1 = torch.from_numpy(packed["wrist"][idx1]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    st1 = torch.from_numpy(packed["states"][idx1]).to(engine.device)
                    ov2 = torch.from_numpy(packed["overhead"][idx2]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    wr2 = torch.from_numpy(packed["wrist"][idx2]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                    st2 = torch.from_numpy(packed["states"][idx2]).to(engine.device)
                    ep_ids = torch.from_numpy(packed["ep_ids"][idx]).to(engine.device)
                    prev_a = torch.from_numpy(packed["prev_actions"][idx]).to(engine.device)
                    chunk_gt = torch.from_numpy(packed["action_chunks"][idx]).to(engine.device)

                    with torch.no_grad():
                        z_tgt_all = engine.target_projector(
                            engine.target_encoder(torch.cat([ov1, ov2], 0), torch.cat([wr1, wr2], 0), torch.cat([st1, st2], 0)),
                            batch_norm_no_track=True,
                        )
                        z_next_tgt, z_next2_tgt = torch.split(z_tgt_all, [eff_batch, eff_batch], 0)
                        z_goal_tgt = epoch_goal_z[ep_ids]

                    opt_s1.zero_grad(set_to_none=True)
                    ov0_aug = (ov0 + 0.015 * torch.randn_like(ov0)).clamp(0.0, 1.0)
                    wr0_aug = (wr0 + 0.015 * torch.randn_like(wr0)).clamp(0.0, 1.0)
                    st0_aug = st0 + 0.015 * torch.randn_like(st0)
                    h_all = engine.encoder(torch.cat([ov0_aug, ov1], 0), torch.cat([wr0_aug, wr1], 0), torch.cat([st0_aug, st1], 0))
                    h_t, h_next = torch.split(h_all, [eff_batch, eff_batch], 0)
                    z_t = engine.projector(h_t)
                    z_next = engine.projector(h_next)

                    z_p1 = engine.predictor(z_t, chunk_gt[:, 0, :])
                    z_p2 = engine.predictor(z_p1, chunk_gt[:, 1, :])
                    fwd_loss = torch.nn.functional.mse_loss(z_p1, z_next_tgt) + 0.7 * torch.nn.functional.mse_loss(z_p2, z_next2_tgt)

                    drop_mask = (torch.rand(eff_batch, 1, device=engine.device) > 0.70).float()
                    noisy_prev = (prev_a + 0.08 * torch.randn_like(prev_a)) * drop_mask
                    z_pol = z_t.detach() if engine.regularizer == "vanilla" else z_t
                    pred_loc = engine.intact(z_pol, z_next - z_t, noisy_prev)
                    pred_goal = engine.intact(z_pol, z_goal_tgt.detach() - z_pol, noisy_prev)
                    loc_loss = ((pred_loc - chunk_gt).pow(2) * engine._chunk_weights).mean()
                    goal_loss = ((pred_goal - chunk_gt).pow(2) * engine._chunk_weights).mean() + 0.35 * torch.nn.functional.l1_loss(pred_goal[:, :, 5], chunk_gt[:, :, 5])
                    reg_loss = engine._compute_regularizer_loss(h_t, z_t)
                    dec_loss = torch.nn.functional.mse_loss(engine.decoder(z_t), ov0)
                    probe_loss = torch.nn.functional.mse_loss(engine.joint_probe(z_t), st0)

                    fwd_w = 1.6 if engine.regularizer == "vanilla" else 0.8
                    loc_w = 0.5 if engine.regularizer == "vanilla" else 1.5
                    goal_w = 1.0 if engine.regularizer == "vanilla" else 8.0
                    total = fwd_w * fwd_loss + loc_w * loc_loss + goal_w * goal_loss + reg_loss + 0.45 * dec_loss + 0.45 * probe_loss
                    total.backward()
                    torch.nn.utils.clip_grad_norm_(all_params, 2.5)
                    opt_s1.step()
                    engine._update_ema()

                    acc_tot += float(total.item())
                    acc_fwd += float(fwd_loss.item())
                    acc_loc += float(loc_loss.item())
                    acc_goal += float(goal_loss.item())
                    acc_reg += float(reg_loss.item())

                rep = engine._calibrate_bn_and_evaluate_rank(packed, update_bn=False, max_samples=320)
                m = {
                    "epoch": ep_num,
                    "totalLoss": round(acc_tot / stage1_steps, 4),
                    "fwdLoss": round(acc_fwd / stage1_steps, 4),
                    "localActionLoss": round(acc_loc / stage1_steps, 4),
                    "goalActionLoss": round(acc_goal / stage1_steps, 4),
                    "regLoss": round(acc_reg / stage1_steps, 4),
                    **rep,
                }
                engine.metrics_history.append(m)
                engine._weights_version += 1
                yield format_sse(
                    "epoch",
                    {
                        "bench": bench_id,
                        "regularizer": reg_mode,
                        "epoch": ep_num,
                        "totalEpochs": total_epochs,
                        "metrics": m,
                        "progress": round(ep_num / float(total_epochs), 3),
                    },
                )
                await asyncio.sleep(0)

            if not st.stop_training_flag:
                frozen_stats = engine._calibrate_bn_and_evaluate_rank(packed, update_bn=True, max_samples=512)
                tables = engine._precompute_frozen_latents(packed)
                head_params = (
                    list(engine.predictor.parameters())
                    + list(engine.intact.parameters())
                    + list(engine.decoder.parameters())
                    + list(engine.joint_probe.parameters())
                )
                s2_epochs = max(1, total_epochs - stage1_ep)
                opt_s2 = torch.optim.AdamW(head_params, lr=2.6e-3, weight_decay=1e-4)
                last_reg = float(engine.metrics_history[-1]["regLoss"]) if engine.metrics_history else 0.0

                engine.encoder.eval()
                engine.projector.eval()
                engine.predictor.train()
                engine.intact.train()
                engine.decoder.train()
                engine.joint_probe.train()

                for s2_ep in range(1, s2_epochs + 1):
                    if st.stop_training_flag:
                        break
                    frac = (s2_ep - 1) / float(max(1, s2_epochs - 1))
                    lr = 1.8e-4 + 0.5 * (2.6e-3 - 1.8e-4) * (1.0 + float(np.cos(np.pi * frac)))
                    for pg in opt_s2.param_groups:
                        pg["lr"] = lr

                    acc_tot = acc_fwd = acc_loc = acc_goal = 0.0
                    for step_i in range(stage2_steps):
                        idx_np = rng.choice(pool, size=eff_batch, replace=True)
                        idx_t = torch.from_numpy(idx_np).to(engine.device)
                        z_t = tables["z_all"][idx_t]
                        z_next = tables["z_all"][tables["next_idx"][idx_t]]
                        z_next2 = tables["z_all"][tables["next2_idx"][idx_t]]
                        z_goal = tables["z_goals"][tables["ep_ids"][idx_t]]
                        st0 = tables["states"][idx_t]
                        prev_a = tables["prev_actions"][idx_t]
                        chunk_gt = tables["action_chunks"][idx_t]

                        opt_s2.zero_grad(set_to_none=True)
                        z_noisy = z_t + 0.06 * torch.randn_like(z_t)
                        z_p1 = engine.predictor(z_noisy, chunk_gt[:, 0, :])
                        z_p2 = engine.predictor(z_p1, chunk_gt[:, 1, :])
                        fwd_loss = torch.nn.functional.mse_loss(z_p1, z_next) + 0.7 * torch.nn.functional.mse_loss(z_p2, z_next2)
                        drop_mask = (torch.rand(eff_batch, 1, device=engine.device) > 0.70).float()
                        noisy_prev = (prev_a + 0.08 * torch.randn_like(prev_a)) * drop_mask
                        pred_loc = engine.intact(z_noisy, z_next - z_noisy, noisy_prev)
                        pred_goal = engine.intact(z_noisy, z_goal - z_noisy, noisy_prev)
                        loc_loss = ((pred_loc - chunk_gt).pow(2) * engine._chunk_weights).mean()
                        goal_loss = ((pred_goal - chunk_gt).pow(2) * engine._chunk_weights).mean() + 0.35 * torch.nn.functional.l1_loss(pred_goal[:, :, 5], chunk_gt[:, :, 5])
                        probe_loss = torch.nn.functional.mse_loss(engine.joint_probe(z_t), st0)
                        if step_i % 3 == 0:
                            ov0 = torch.from_numpy(packed["overhead"][idx_np]).to(engine.device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
                            dec_loss = torch.nn.functional.mse_loss(engine.decoder(z_t), ov0)
                        else:
                            dec_loss = torch.zeros((), device=engine.device)
                        total = 1.2 * fwd_loss + 0.5 * loc_loss + 6.5 * goal_loss + 0.65 * dec_loss + 0.5 * probe_loss
                        total.backward()
                        torch.nn.utils.clip_grad_norm_(head_params, 2.5)
                        opt_s2.step()

                        acc_tot += float(total.item())
                        acc_fwd += float(fwd_loss.item())
                        acc_loc += float(loc_loss.item())
                        acc_goal += float(goal_loss.item())

                    ep_global = stage1_ep + s2_ep
                    m = {
                        "epoch": ep_global,
                        "totalLoss": round(acc_tot / stage2_steps, 4),
                        "fwdLoss": round(acc_fwd / stage2_steps, 4),
                        "localActionLoss": round(acc_loc / stage2_steps, 4),
                        "goalActionLoss": round(acc_goal / stage2_steps, 4),
                        "regLoss": last_reg,
                        **frozen_stats,
                    }
                    engine.metrics_history.append(m)
                    engine._weights_version += 1
                    yield format_sse(
                        "epoch",
                        {
                            "bench": bench_id,
                            "regularizer": reg_mode,
                            "epoch": ep_global,
                            "totalEpochs": total_epochs,
                            "metrics": m,
                            "progress": round(ep_global / float(total_epochs), 3),
                        },
                    )
                    await asyncio.sleep(0)

                engine.ready = True
                engine._invalidate_goal_cache()
                engine.reset_rollout_state()
                rate, _ = evaluate_policy_in_mujoco(
                    st.demo_env, engine, req.taskKind, num_episodes=5, seed=8888, min_target_offset=0.02
                )
                engine.eval_success_rate = rate
                save_path = st.checkpoint_path(req.taskKind, reg_mode)
                should_save = not save_path.exists()
                if not should_save:
                    try:
                        prev_ckpt = torch.load(save_path, map_location="cpu", weights_only=False)
                        prev_rate = prev_ckpt.get("eval_success_rate")
                        if prev_rate is None or rate >= float(prev_rate):
                            should_save = True
                    except Exception:
                        should_save = True
                if should_save:
                    engine.save_checkpoint(save_path, req.taskKind)

        st.primary_env.reset(randomize=True, jitter_scale=0.85, min_target_offset=0.024 if req.compareVanilla else 0.0)
        st.primary_prev_action = st.primary_env.get_joints()
        st.primary_engine.reset_rollout_state()
        if st.arena_mode == "compare":
            st.left_env.copy_state_from(st.primary_env)
            st.left_prev_action = st.left_env.get_joints()
            st.left_engine.reset_rollout_state()
        st.refresh_goal_caches()

        done_payload: Dict[str, object] = {
            "taskKind": req.taskKind,
            "regularizer": req.regularizer,
            "state": st.get_arena_state_payload(),
            "primarySummary": st.primary_engine.get_summary(),
            "metrics": list(st.primary_engine.metrics_history),
            "evalSuccessRate": st.primary_engine.eval_success_rate,
            "stopped": st.stop_training_flag,
        }
        if st.arena_mode == "compare":
            done_payload["leftSummary"] = st.left_engine.get_summary()
            done_payload["leftMetrics"] = list(st.left_engine.metrics_history)
        yield format_sse("done", done_payload)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.post("/policy/dagger")
async def policy_dagger(req: DaggerRequest) -> StreamingResponse:
    st = get_studio()
    st.stop_training_flag = False

    async def event_stream() -> AsyncGenerator[str, None]:
        yield format_sse(
            "progress",
            {
                "stage": "recovering",
                "message": "Synthesizing MuJoCo DAgger recovery trajectory from live state...",
                "progress": 0.1,
            },
        )
        await asyncio.sleep(0)

        recovery_eps: List[Dict[str, object]] = []
        st.demo_env.copy_state_from(st.primary_env)
        rec_ep = collect_expert_episode(st.demo_env, preserve_current_state=True, capture_images=True)
        if len(rec_ep["states"]) >= 4:
            recovery_eps.append(rec_ep)

        for _ in range(4):
            st.demo_env.copy_state_from(st.primary_env)
            tx, ty, tz = st.demo_env.get_object_pos_three(st.demo_env.config.target_object_id)
            st.demo_env.set_object_pose(
                st.demo_env.config.target_object_id,
                tx + float(np.random.uniform(-0.012, 0.012)),
                ty,
                tz + float(np.random.uniform(-0.012, 0.012)),
            )
            alt_ep = collect_expert_episode(st.demo_env, preserve_current_state=True, capture_images=True)
            if len(alt_ep["states"]) >= 4:
                recovery_eps.append(alt_ep)
            await asyncio.sleep(0)

        replay = list(st.cached_demos.get(st.active_task, [])[:16])
        if len(replay) < 8:
            st.demo_env.set_task(st.active_task, randomize=False)
            for i in range(8):
                ep = collect_expert_episode(st.demo_env, randomize=True, jitter_scale=0.8, capture_images=True)
                if ep["success"]:
                    replay.append(ep)
            st.cached_demos[st.active_task] = replay

        combined = recovery_eps + replay
        weights = [4] * len(recovery_eps) + [1] * len(replay)

        yield format_sse(
            "progress",
            {
                "stage": "finetuning",
                "message": f"Fine-tuning INTACT-JEPA on {len(recovery_eps)} recovery + {len(replay)} replay episodes...",
                "progress": 0.3,
            },
        )
        await asyncio.sleep(0)

        if combined:
            collected_metrics: List[Dict[str, object]] = []

            def on_ep(m: Dict[str, object], prog: float) -> None:
                collected_metrics.append(m)

            st.primary_engine.train_episodes(
                combined,
                epochs=req.epochs,
                batch_size=64,
                fresh=False,
                episode_weights=weights,
                on_epoch=on_ep,
                should_stop=lambda: st.stop_training_flag,
            )
            for idx, m in enumerate(collected_metrics):
                yield format_sse(
                    "progress",
                    {
                        "stage": "finetuning",
                        "message": f"DAgger epoch {idx + 1}/{req.epochs}",
                        "epoch": m["epoch"],
                        "totalEpochs": req.epochs,
                        "metrics": m,
                        "progress": round(0.3 + 0.7 * ((idx + 1) / float(max(1, len(collected_metrics)))), 3),
                    },
                )
                await asyncio.sleep(0)

        st.primary_engine.reset_rollout_state()
        st.refresh_goal_caches()
        yield format_sse(
            "done",
            {
                "state": st.get_arena_state_payload(),
                "summary": st.primary_engine.get_summary(),
                "metrics": list(st.primary_engine.metrics_history),
                "recovered": bool(recovery_eps and recovery_eps[0]["success"]),
            },
        )

    return StreamingResponse(event_stream(), media_type="text/event-stream")


@app.get("/export/lerobot")
async def export_lerobot(taskKind: TaskKind = Query(default="pick_place")) -> JSONResponse:
    st = get_studio()
    ckpt_path = st.checkpoint_path(taskKind, st.primary_engine.regularizer)
    bundle = {
        "format": "lerobot-so101-intact-jepa-v2",
        "robot": {
            "type": "so101_follower",
            "dof": JOINT_COUNT,
            "actuator": "feetech_sts3215",
            "baud_rate": 1000000,
            "joint_names": list(SO101_JOINT_NAMES),
            "joint_limits_rad": SO101_LIMITS.tolist(),
        },
        "engine": {
            "physics": "mujoco",
            "mujoco_version": mujoco.__version__,
            "torch_version": torch.__version__,
            "device": str(st.device),
            "obs_size": OBS_SIZE,
            "latent_dim": LATENT_DIM,
            "action_chunk_size": ACTION_CHUNK_SIZE,
        },
        "task_kind": taskKind,
        "checkpoint": {
            "path": str(ckpt_path.name),
            "exists": ckpt_path.exists(),
            "size_bytes": ckpt_path.stat().st_size if ckpt_path.exists() else 0,
            "summary": st.primary_engine.get_summary(),
        },
        "metrics_history": st.primary_engine.metrics_history,
        "available_checkpoints": st.available_checkpoints(),
    }
    return JSONResponse(
        content=bundle,
        headers={
            "Content-Disposition": f'attachment; filename="easyjepa-so101-{taskKind}.json"',
        },
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8765, log_level="warning")
