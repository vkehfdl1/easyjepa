from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle
import sys
import time
from typing import Dict, List, Tuple

ROOT_DIR = str(pathlib.Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import mujoco
import numpy as np

from engine.intact_jepa import IntactJepaPyTorchEngine, RegularizerMode
from engine.mujoco_env import (
    HOME_JOINTS,
    MuJoCoSO101Env,
    SharedMuJoCoRenderer,
    TaskKind,
    _xml_path,
    collect_expert_episode,
)

CHECKPOINT_DIR = pathlib.Path(__file__).resolve().parent / "checkpoints"
DEMO_CACHE_DIR = pathlib.Path("/tmp/easyjepa_mujoco_demos_v3")


def collect_task_demos(
    env: MuJoCoSO101Env,
    task_kind: TaskKind,
    num_demos: int,
    seed: int,
) -> List[Dict[str, object]]:
    DEMO_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = DEMO_CACHE_DIR / f"{task_kind}_{num_demos}_{seed}.pkl"
    if cache_file.exists():
        with cache_file.open("rb") as f:
            return pickle.load(f)

    env.rng = np.random.default_rng(seed)
    env.set_task(task_kind, randomize=False)
    tgt_meta = next(m for m in env.config.objects if m.obj_id == env.config.target_object_id)
    sx, sy, sz = tgt_meta.spawn_center

    grid_x = np.linspace(-tgt_meta.jitter_x, tgt_meta.jitter_x, 9)
    grid_z = np.linspace(-tgt_meta.jitter_z, tgt_meta.jitter_z, 5)
    grid_cells = [(float(gx), float(gz)) for gz in grid_z for gx in grid_x]

    demos: List[Dict[str, object]] = []
    attempts = 0
    max_attempts = int(num_demos * 1.4) + 12

    while len(demos) < num_demos and attempts < max_attempts:
        idx = len(demos)
        if idx < len(grid_cells) * 2:
            gx, gz = grid_cells[idx % len(grid_cells)]
            env.reset(randomize=True, jitter_scale=0.85)
            jx = gx + float(env.rng.uniform(-0.004, 0.004))
            jz = gz + float(env.rng.uniform(-0.004, 0.004))
            cx = max(-0.125, min(0.125, sx + jx))
            cz = max(0.125, min(0.215, sz + jz))
            env.set_object_pose(tgt_meta.obj_id, cx, tgt_meta.half_height, cz)
            env.set_joints_immediate(HOME_JOINTS)
            ep = collect_expert_episode(env, preserve_current_state=True, capture_images=True)
        else:
            jitter = 0.0 if idx == len(grid_cells) * 2 else 1.0
            ep = collect_expert_episode(env, randomize=(jitter > 0), jitter_scale=jitter, capture_images=True)
        attempts += 1
        if ep["success"] and len(ep["states"]) >= 8:
            demos.append(ep)

    with cache_file.open("wb") as f:
        pickle.dump(demos, f)
    return demos


def evaluate_policy_in_mujoco(
    env: MuJoCoSO101Env,
    engine: IntactJepaPyTorchEngine,
    task_kind: TaskKind,
    num_episodes: int = 10,
    seed: int = 9001,
    min_target_offset: float = 0.022,
    max_steps: int = 135,
) -> Tuple[float, Dict[str, object]]:
    env.rng = np.random.default_rng(seed)
    env.set_task(task_kind, randomize=False)
    successes = 0
    latencies: List[float] = []
    final_dists: List[float] = []
    jerk_scores: List[float] = []

    for i in range(num_episodes):
        env.reset(
            randomize=True,
            jitter_scale=0.9,
            min_target_offset=min_target_offset if task_kind == "pick_place" else 0.0,
        )
        engine.reset_rollout_state()
        goal_over, goal_wrist, goal_state = env.render_goal_observation()
        prev_action = env.get_joints()
        prev_vel = np.zeros(6, dtype=np.float32)
        ep_jerks: List[float] = []
        ep_success = False
        ever_grasped = False

        for step in range(max_steps):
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
                control_mode="intact",
                include_energy_grid=False,
                include_vision=False,
                use_temporal_ensemble=True,
            )
            latencies.append(float(pred["latencyMs"]))
            act = np.asarray(pred["action"], dtype=np.float32)
            env.step_action(act)
            if env.detect_grasped_object_id() == env.config.target_object_id:
                ever_grasped = True
            nxt_q = env.get_joints()
            vel = nxt_q - cur_q
            if step > 0:
                ep_jerks.append(float(np.linalg.norm(vel[:5] - prev_vel[:5])))
            prev_vel = vel
            prev_action = act

            ok, dist = env.evaluate_goal()
            if ok:
                ep_success = True
                final_dists.append(dist)
                break

        if not ep_success:
            _, dist = env.evaluate_goal()
            final_dists.append(dist)
            print(
                f"    eval_ep={i} MISS dist={dist*1000:.1f}mm grasped={ever_grasped}",
                flush=True,
            )
        else:
            successes += 1
        if ep_jerks:
            jerk_scores.append(float(np.mean(ep_jerks)))

    rate = successes / float(max(1, num_episodes))
    return rate, {
        "successes": successes,
        "episodes": num_episodes,
        "successRate": round(rate, 4),
        "avgLatencyMs": round(float(np.mean(latencies)) if latencies else 0.0, 2),
        "avgFinalDistMm": round(float(np.mean(final_dists)) * 1000.0 if final_dists else 0.0, 1),
        "avgSmoothnessDeltaRad": round(float(np.mean(jerk_scores)) if jerk_scores else 0.0, 4),
    }


def train_and_verify(selected_tasks: List[str]) -> None:
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = CHECKPOINT_DIR / "benchmark_summary.json"
    report: Dict[str, object] = {}
    if summary_path.exists():
        try:
            report = json.loads(summary_path.read_text())
        except Exception:
            report = {}

    shared_model = mujoco.MjModel.from_xml_path(_xml_path())
    shared_renderer = SharedMuJoCoRenderer(shared_model)
    env = MuJoCoSO101Env("pick_place", shared_model=shared_model, shared_renderer=shared_renderer, seed=101)
    t_global = time.perf_counter()

    try:
        if "pick_place" in selected_tasks:
            print("Collecting 180 stratified MuJoCo pick_place demos...", flush=True)
            t0 = time.perf_counter()
            pick_demos = collect_task_demos(env, "pick_place", num_demos=180, seed=1001)
            print(f"Collected {len(pick_demos)} pick_place demos in {time.perf_counter() - t0:.1f}s", flush=True)

            for reg in ("sadl", "vanilla"):
                reg_mode: RegularizerMode = reg
                engine = IntactJepaPyTorchEngine(regularizer=reg_mode)
                t1 = time.perf_counter()
                epochs = 48 if reg_mode == "sadl" else 34
                history = engine.train_episodes(
                    pick_demos,
                    epochs=epochs,
                    batch_size=128,
                    fresh=True,
                    on_epoch=lambda m, p, r=reg_mode, tot=epochs: (
                        print(
                            f"  [pick_place/{r}] ep={m['epoch']} encRank={m['encoderRank']}/128 "
                            f"projRank={m['projectorRank']}/128 goalLoss={m['goalActionLoss']} fwdLoss={m['fwdLoss']}",
                            flush=True,
                        )
                        if m["epoch"] in (1, 15, 30, tot)
                        else None
                    ),
                )
                train_s = time.perf_counter() - t1
                rate, eval_info = evaluate_policy_in_mujoco(
                    env, engine, "pick_place", num_episodes=10, seed=9001, min_target_offset=0.024
                )
                engine.eval_success_rate = rate
                ckpt_path = CHECKPOINT_DIR / f"pick_place_{reg_mode}.pt"
                engine.save_checkpoint(ckpt_path, "pick_place")
                size_mb = ckpt_path.stat().st_size / (1024 * 1024)
                last = history[-1]
                report[f"pick_place_{reg_mode}"] = {
                    "trainSeconds": round(train_s, 1),
                    "sizeMb": round(size_mb, 2),
                    "params": engine.parameter_count(),
                    "finalMetrics": last,
                    "eval": eval_info,
                }
                print(
                    f"SAVED {ckpt_path.name} ({size_mb:.2f}MB) | eval={eval_info['successes']}/10 "
                    f"| encRank={last['encoderRank']}/128 | goalLoss={last['goalActionLoss']} | lat={eval_info['avgLatencyMs']}ms",
                    flush=True,
                )

        for task_kind, num_demos, epochs, seed in (
            ("stack", 180, 48, 2002),
            ("push", 150, 46, 3003),
        ):
            if task_kind not in selected_tasks:
                continue
            print(f"Collecting {num_demos} stratified MuJoCo {task_kind} demos...", flush=True)
            t0 = time.perf_counter()
            demos = collect_task_demos(env, task_kind, num_demos=num_demos, seed=seed)
            print(f"Collected {len(demos)} {task_kind} demos in {time.perf_counter() - t0:.1f}s", flush=True)

            engine = IntactJepaPyTorchEngine(regularizer="sadl")
            t1 = time.perf_counter()
            history = engine.train_episodes(
                demos,
                epochs=epochs,
                batch_size=128,
                fresh=True,
                on_epoch=lambda m, p, tk=task_kind, tot=epochs: (
                    print(
                        f"  [{tk}/sadl] ep={m['epoch']} encRank={m['encoderRank']}/128 "
                        f"projRank={m['projectorRank']}/128 goalLoss={m['goalActionLoss']} fwdLoss={m['fwdLoss']}",
                        flush=True,
                    )
                    if m["epoch"] in (1, 15, 30, tot)
                    else None
                ),
            )
            train_s = time.perf_counter() - t1
            rate, eval_info = evaluate_policy_in_mujoco(
                env, engine, task_kind, num_episodes=10, seed=9001 + seed, min_target_offset=0.0
            )
            engine.eval_success_rate = rate
            ckpt_path = CHECKPOINT_DIR / f"{task_kind}_sadl.pt"
            engine.save_checkpoint(ckpt_path, task_kind)
            size_mb = ckpt_path.stat().st_size / (1024 * 1024)
            last = history[-1]
            report[f"{task_kind}_sadl"] = {
                "trainSeconds": round(train_s, 1),
                "sizeMb": round(size_mb, 2),
                "params": engine.parameter_count(),
                "finalMetrics": last,
                "eval": eval_info,
            }
            print(
                f"SAVED {ckpt_path.name} ({size_mb:.2f}MB) | eval={eval_info['successes']}/10 "
                f"| encRank={last['encoderRank']}/128 | goalLoss={last['goalActionLoss']} | lat={eval_info['avgLatencyMs']}ms",
                flush=True,
            )

        summary_path.write_text(json.dumps(report, indent=2))
        print(f"RUN COMPLETE in {time.perf_counter() - t_global:.1f}s", flush=True)
        print(json.dumps(report, indent=2), flush=True)
    finally:
        env.close()
        shared_renderer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", default=["pick_place", "stack", "push"])
    args = parser.parse_args()
    train_and_verify(args.tasks)
