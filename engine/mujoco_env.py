from __future__ import annotations

import base64
import copy
import io
import math
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Tuple

import mujoco
import numpy as np
from PIL import Image

TaskKind = Literal["pick_place", "stack", "push"]

OBS_SIZE = 64
JOINT_COUNT = 6
CONTROL_DT = 0.04
SUBSTEPS_PER_CONTROL = 20

GRIPPER_OPEN = 1.05
GRIPPER_CLOSED = 0.08

SO101_BASE_HEIGHT = 0.062
SO101_UPPER_ARM = 0.1159
SO101_FOREARM = 0.135
SO101_GRIPPER_LEN = 0.092
JAW_MIN_HALF_GAP = 0.0105
JAW_OPEN_EXTRA_HALF_GAP = 0.024

SO101_JOINT_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)

SO101_LIMITS = np.array(
    [
        [-1.91986, 1.91986],
        [-1.74533, 1.74533],
        [-1.69, 1.69],
        [-1.65806, 1.65806],
        [-2.74385, 2.84121],
        [-0.17453, 1.74533],
    ],
    dtype=np.float32,
)

HOME_JOINTS = np.array([0.0, 0.06, 1.32, 1.62, 0.0, 0.95], dtype=np.float32)

MAX_ARM_SPEED = np.array([2.6, 2.6, 2.6, 2.9, 4.0, 6.5], dtype=np.float32)

PARK_POSITIONS: Dict[str, Tuple[float, float, float]] = {
    "red_cube": (0.0, 1.45, 0.015),
    "orange_cube": (0.08, 1.45, 0.015),
    "blue_base": (-0.08, 1.45, 0.016),
    "cyan_puck": (0.16, 1.45, 0.013),
}


@dataclass
class ObjectMeta:
    obj_id: str
    label: str
    shape: Literal["cube", "cylinder"]
    color: str
    size: float
    half_height: float
    spawn_center: Tuple[float, float, float]
    jitter_x: float
    jitter_z: float


@dataclass
class ZoneMeta:
    zone_id: str
    label: str
    color: str
    rgba: Tuple[float, float, float, float]
    position: Tuple[float, float, float]
    radius: float


@dataclass
class TaskConfig:
    task_kind: TaskKind
    name: str
    goal_text: str
    target_object_id: str
    destination_zone_id: Optional[str]
    destination_object_id: Optional[str]
    objects: List[ObjectMeta]
    zones: List[ZoneMeta]


TASK_CONFIGS: Dict[TaskKind, TaskConfig] = {
    "pick_place": TaskConfig(
        task_kind="pick_place",
        name="Pick & Place",
        goal_text="Pick the red cube and place it on the green target pad",
        target_object_id="red_cube",
        destination_zone_id="green_pad",
        destination_object_id=None,
        objects=[
            ObjectMeta(
                obj_id="red_cube",
                label="Red Cube",
                shape="cube",
                color="#ef4444",
                size=0.028,
                half_height=0.014,
                spawn_center=(-0.072, 0.014, 0.165),
                jitter_x=0.04,
                jitter_z=0.028,
            )
        ],
        zones=[
            ZoneMeta(
                zone_id="green_pad",
                label="Green Pad",
                color="#10b981",
                rgba=(0.06, 0.73, 0.51, 1.0),
                position=(0.072, 0.001, 0.165),
                radius=0.044,
            )
        ],
    ),
    "stack": TaskConfig(
        task_kind="stack",
        name="Precision Stack",
        goal_text="Pick the orange cube and stack it cleanly onto the blue base",
        target_object_id="orange_cube",
        destination_zone_id=None,
        destination_object_id="blue_base",
        objects=[
            ObjectMeta(
                obj_id="orange_cube",
                label="Orange Cube",
                shape="cube",
                color="#f97316",
                size=0.026,
                half_height=0.013,
                spawn_center=(-0.068, 0.013, 0.168),
                jitter_x=0.026,
                jitter_z=0.02,
            ),
            ObjectMeta(
                obj_id="blue_base",
                label="Blue Base",
                shape="cube",
                color="#3b82f6",
                size=0.030,
                half_height=0.015,
                spawn_center=(0.064, 0.015, 0.165),
                jitter_x=0.012,
                jitter_z=0.012,
            ),
        ],
        zones=[],
    ),
    "push": TaskConfig(
        task_kind="push",
        name="Contact Push",
        goal_text="Push the cyan puck across the table into the amber goal zone",
        target_object_id="cyan_puck",
        destination_zone_id="amber_zone",
        destination_object_id=None,
        objects=[
            ObjectMeta(
                obj_id="cyan_puck",
                label="Cyan Puck",
                shape="cylinder",
                color="#06b6d4",
                size=0.032,
                half_height=0.0115,
                spawn_center=(-0.056, 0.0115, 0.168),
                jitter_x=0.022,
                jitter_z=0.018,
            )
        ],
        zones=[
            ZoneMeta(
                zone_id="amber_zone",
                label="Amber Zone",
                color="#f59e0b",
                rgba=(0.96, 0.62, 0.04, 1.0),
                position=(0.066, 0.001, 0.168),
                radius=0.045,
            )
        ],
    ),
}


def clamp_joints(joints: np.ndarray) -> np.ndarray:
    arr = np.asarray(joints, dtype=np.float32)
    return np.clip(arr, SO101_LIMITS[:, 0], SO101_LIMITS[:, 1])


def normalize_joints(joints: np.ndarray) -> np.ndarray:
    clamped = clamp_joints(joints)
    lo = SO101_LIMITS[:, 0]
    hi = SO101_LIMITS[:, 1]
    return ((clamped - lo) / (hi - lo)) * 2.0 - 1.0


def denormalize_joints(norm: np.ndarray) -> np.ndarray:
    arr = np.clip(np.asarray(norm, dtype=np.float32), -1.0, 1.0)
    lo = SO101_LIMITS[:, 0]
    hi = SO101_LIMITS[:, 1]
    return lo + 0.5 * (arr + 1.0) * (hi - lo)


def compute_jaw_half_gap(gripper: float) -> float:
    open_frac = max(0.0, min(1.25, (gripper - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)))
    return JAW_MIN_HALF_GAP + open_frac * JAW_OPEN_EXTRA_HALF_GAP


def three_to_mj_pos(x: float, y: float, z: float) -> Tuple[float, float, float]:
    return (float(x), float(-z), float(y))


def mj_to_three_pos(pos: np.ndarray) -> Dict[str, float]:
    return {
        "x": float(pos[0]),
        "y": float(pos[2]),
        "z": float(-pos[1]),
    }


def mj_to_three_quat(quat_wxyz: np.ndarray) -> Dict[str, float]:
    w, qx, qy, qz = float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3])
    return {
        "x": qx,
        "y": qz,
        "z": -qy,
        "w": w,
    }


def compute_fk_tip_three(joints: np.ndarray) -> Dict[str, float]:
    q = clamp_joints(joints)
    pan, lift, elbow, wrist = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    r_elbow = SO101_UPPER_ARM * math.sin(lift)
    y_elbow = SO101_BASE_HEIGHT + SO101_UPPER_ARM * math.cos(lift)
    phi2 = lift + elbow
    r_wrist = r_elbow + SO101_FOREARM * math.sin(phi2)
    y_wrist = y_elbow + SO101_FOREARM * math.cos(phi2)
    phi3 = phi2 + wrist
    r_tip = r_wrist + SO101_GRIPPER_LEN * math.sin(phi3)
    y_tip = y_wrist + SO101_GRIPPER_LEN * math.cos(phi3)
    return {
        "x": r_tip * math.sin(pan),
        "y": y_tip,
        "z": r_tip * math.cos(pan),
    }


def _solve_planar_ik(r_tip: float, y_tip: float, pitch: float) -> Tuple[float, float, float, float]:
    r_wrist = max(0.025, r_tip - SO101_GRIPPER_LEN * math.sin(pitch))
    y_wrist = y_tip - SO101_GRIPPER_LEN * math.cos(pitch)
    dr = r_wrist
    dy = y_wrist - SO101_BASE_HEIGHT

    min_reach = abs(SO101_FOREARM - SO101_UPPER_ARM) + 0.01
    max_reach = SO101_UPPER_ARM + SO101_FOREARM - 0.004
    raw_dist = math.hypot(dr, dy)
    dist = max(min_reach, min(max_reach, raw_dist))
    scale = dist / raw_dist if raw_dist > 1e-6 else 1.0
    c_dr = dr * scale
    c_dy = dy * scale

    cos_elbow = max(
        -1.0,
        min(
            1.0,
            (dist * dist - SO101_UPPER_ARM * SO101_UPPER_ARM - SO101_FOREARM * SO101_FOREARM)
            / (2.0 * SO101_UPPER_ARM * SO101_FOREARM),
        ),
    )
    elbow = max(float(SO101_LIMITS[2, 0]), min(float(SO101_LIMITS[2, 1]), math.acos(cos_elbow)))
    target_angle = math.atan2(c_dr, c_dy)
    beta = math.atan2(
        SO101_FOREARM * math.sin(elbow),
        SO101_UPPER_ARM + SO101_FOREARM * math.cos(elbow),
    )
    lift = max(float(SO101_LIMITS[1, 0]), min(float(SO101_LIMITS[1, 1]), target_angle - beta))
    raw_wrist = pitch - (lift + elbow)
    wrist = max(float(SO101_LIMITS[3, 0]), min(float(SO101_LIMITS[3, 1]), raw_wrist))
    return lift, elbow, wrist, raw_wrist


def solve_so101_ik(
    x: float,
    y: float,
    z: float,
    desired_pitch: float = math.pi,
    wrist_roll: float = 0.0,
    gripper: float = GRIPPER_OPEN,
) -> np.ndarray:
    safe_z = max(0.055, float(z))
    pan = max(float(SO101_LIMITS[0, 0]), min(float(SO101_LIMITS[0, 1]), math.atan2(float(x), safe_z)))
    r_tip = math.hypot(float(x), safe_z)
    lift, elbow, wrist, raw_wrist = _solve_planar_ik(r_tip, float(y), desired_pitch)
    if abs(raw_wrist - wrist) > 0.005:
        feasible_pitch = lift + elbow + wrist
        lift, elbow, wrist, _ = _solve_planar_ik(r_tip, float(y), feasible_pitch)
    roll = max(float(SO101_LIMITS[4, 0]), min(float(SO101_LIMITS[4, 1]), float(wrist_roll)))
    grip = max(float(SO101_LIMITS[5, 0]), min(float(SO101_LIMITS[5, 1]), float(gripper)))
    return np.array([pan, lift, elbow, wrist, roll, grip], dtype=np.float32)


def rgb_array_to_png_data_url(rgb_u8: np.ndarray) -> str:
    img = Image.fromarray(rgb_u8, mode="RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _xml_path() -> str:
    return str(pathlib.Path(__file__).resolve().parent / "so101_scene.xml")


class SharedMuJoCoRenderer:
    def __init__(self, model: mujoco.MjModel, size: int = OBS_SIZE) -> None:
        self.size = size
        self._renderer = mujoco.Renderer(model, height=size, width=size)

    def render_camera(self, data: mujoco.MjData, camera_name: str) -> np.ndarray:
        self._renderer.update_scene(data, camera=camera_name)
        return self._renderer.render().copy()

    def close(self) -> None:
        self._renderer.close()


class MuJoCoSO101Env:
    def __init__(
        self,
        task_kind: TaskKind = "pick_place",
        shared_model: Optional[mujoco.MjModel] = None,
        shared_renderer: Optional[SharedMuJoCoRenderer] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.model = shared_model if shared_model is not None else mujoco.MjModel.from_xml_path(_xml_path())
        self.data = mujoco.MjData(self.model)
        self._owns_renderer = shared_renderer is None
        self.renderer = shared_renderer if shared_renderer is not None else SharedMuJoCoRenderer(self.model, OBS_SIZE)
        self.rng = np.random.default_rng(seed)

        self.task_kind: TaskKind = task_kind
        self.config: TaskConfig = copy.deepcopy(TASK_CONFIGS[task_kind])
        self.goal_text: str = self.config.goal_text
        self.zones: List[ZoneMeta] = copy.deepcopy(self.config.zones)

        self._arm_jnt_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)
            for name in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
        ]
        self._arm_qpos_adr = [int(self.model.jnt_qposadr[j]) for j in self._arm_jnt_ids]
        self._left_jaw_qpos_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "left_jaw_slide")]
        )
        self._right_jaw_qpos_adr = int(
            self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "right_jaw_slide")]
        )
        self._left_jaw_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_jaw_geom"))
        self._right_jaw_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_jaw_geom"))
        self._tip_site_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "tip_site"))
        self._goal_pad_body_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "goal_pad"))
        self._goal_pad_mocap_id = int(self.model.body_mocapid[self._goal_pad_body_id])
        self._goal_pad_geom_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_pad_geom"))
        self._goal_pad_ring_id = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "goal_pad_ring"))

        self._obj_body_ids: Dict[str, int] = {}
        self._obj_geom_ids: Dict[str, int] = {}
        self._obj_qpos_adr: Dict[str, int] = {}
        self._obj_qvel_adr: Dict[str, int] = {}
        for name in ("red_cube", "orange_cube", "blue_base", "cyan_puck"):
            bid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name))
            gid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"{name}_geom"))
            jid = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint"))
            self._obj_body_ids[name] = bid
            self._obj_geom_ids[name] = gid
            self._obj_qpos_adr[name] = int(self.model.jnt_qposadr[jid])
            self._obj_qvel_adr[name] = int(self.model.jnt_dofadr[jid])

        self._cmd_joints = HOME_JOINTS.copy()
        self._gripper_cmd = float(HOME_JOINTS[5])
        self._grabbed_user_obj: Optional[str] = None
        self.step_count = 0
        self.reset(randomize=False)

    def set_task(
        self,
        task_kind: TaskKind,
        goal_text: Optional[str] = None,
        randomize: bool = False,
        jitter_scale: float = 1.0,
    ) -> None:
        self.task_kind = task_kind
        self.config = copy.deepcopy(TASK_CONFIGS[task_kind])
        self.goal_text = goal_text.strip() if goal_text and goal_text.strip() else self.config.goal_text
        self.zones = copy.deepcopy(self.config.zones)
        self.reset(randomize=randomize, jitter_scale=jitter_scale)

    def _sync_goal_pad_visual(self) -> None:
        if self.zones:
            z = self.zones[0]
            mx, my, mz = three_to_mj_pos(z.position[0], 0.0008, z.position[2])
            self.data.mocap_pos[self._goal_pad_mocap_id] = np.array([mx, my, mz], dtype=np.float64)
            self.data.mocap_quat[self._goal_pad_mocap_id] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.model.geom_size[self._goal_pad_geom_id, 0] = z.radius
            self.model.geom_size[self._goal_pad_ring_id, 0] = z.radius * 0.82
            self.model.geom_rgba[self._goal_pad_geom_id] = np.array(z.rgba, dtype=np.float32)
            bright = (
                min(1.0, z.rgba[0] + 0.14),
                min(1.0, z.rgba[1] + 0.14),
                min(1.0, z.rgba[2] + 0.14),
                1.0,
            )
            self.model.geom_rgba[self._goal_pad_ring_id] = np.array(bright, dtype=np.float32)
        else:
            self.data.mocap_pos[self._goal_pad_mocap_id] = np.array([0.0, 1.5, -0.05], dtype=np.float64)

    def _set_free_body_pose(
        self,
        obj_id: str,
        mj_pos: Tuple[float, float, float],
        quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
        mj_linvel: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        q_adr = self._obj_qpos_adr[obj_id]
        v_adr = self._obj_qvel_adr[obj_id]
        self.data.qpos[q_adr : q_adr + 3] = mj_pos
        self.data.qpos[q_adr + 3 : q_adr + 7] = quat_wxyz
        self.data.qvel[v_adr : v_adr + 3] = mj_linvel
        self.data.qvel[v_adr + 3 : v_adr + 6] = 0.0

    def set_joints_immediate(self, joints: np.ndarray) -> None:
        q = clamp_joints(joints)
        for i, adr in enumerate(self._arm_qpos_adr):
            self.data.qpos[adr] = float(q[i])
            self.data.ctrl[i] = float(q[i])
        gap = compute_jaw_half_gap(float(q[5]))
        self.data.qpos[self._left_jaw_qpos_adr] = gap
        self.data.qpos[self._right_jaw_qpos_adr] = gap
        self.data.ctrl[5] = gap
        self.data.ctrl[6] = gap
        self.data.qvel[:7] = 0.0
        self._cmd_joints = q.copy()
        self._gripper_cmd = float(q[5])
        mujoco.mj_forward(self.model, self.data)

    def reset(
        self,
        randomize: bool = False,
        jitter_scale: float = 1.0,
        min_target_offset: float = 0.0,
    ) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.zones = copy.deepcopy(self.config.zones)
        self._grabbed_user_obj = None
        self.step_count = 0

        for name, park_pos in PARK_POSITIONS.items():
            self._set_free_body_pose(name, park_pos)

        placed_positions: List[Tuple[float, float]] = []
        for meta in self.config.objects:
            sx, sy, sz = meta.spawn_center
            best_x, best_z = sx, sz
            if randomize and jitter_scale > 0.0:
                for _ in range(24):
                    jx = float(self.rng.uniform(-meta.jitter_x, meta.jitter_x)) * jitter_scale
                    jz = float(self.rng.uniform(-meta.jitter_z, meta.jitter_z)) * jitter_scale
                    cx = max(-0.125, min(0.125, sx + jx))
                    cz = max(0.125, min(0.215, sz + jz))
                    if meta.obj_id == self.config.target_object_id and min_target_offset > 0.0:
                        if math.hypot(cx - sx, cz - sz) < min_target_offset:
                            continue
                    if any(math.hypot(cx - px, cz - pz) < 0.075 for px, pz in placed_positions):
                        continue
                    best_x, best_z = cx, cz
                    break
            placed_positions.append((best_x, best_z))
            yaw = float(self.rng.uniform(-0.22, 0.22)) * jitter_scale if (randomize and meta.shape == "cube") else 0.0
            quat = (math.cos(yaw * 0.5), 0.0, 0.0, math.sin(yaw * 0.5))
            mj_pos = three_to_mj_pos(best_x, meta.half_height, best_z)
            self._set_free_body_pose(meta.obj_id, mj_pos, quat_wxyz=quat)

        self.set_joints_immediate(HOME_JOINTS)
        self._sync_goal_pad_visual()
        for _ in range(12):
            mujoco.mj_step(self.model, self.data)
        self.set_joints_immediate(HOME_JOINTS)

    def copy_state_from(self, other: MuJoCoSO101Env) -> None:
        self.task_kind = other.task_kind
        self.config = copy.deepcopy(other.config)
        self.goal_text = other.goal_text
        self.zones = copy.deepcopy(other.zones)
        self.data.qpos[:] = other.data.qpos[:]
        self.data.qvel[:] = other.data.qvel[:]
        self.data.ctrl[:] = other.data.ctrl[:]
        self._cmd_joints = other._cmd_joints.copy()
        self._gripper_cmd = other._gripper_cmd
        self._grabbed_user_obj = None
        self.step_count = other.step_count
        self._sync_goal_pad_visual()
        mujoco.mj_forward(self.model, self.data)

    def get_joints(self) -> np.ndarray:
        out = np.zeros(JOINT_COUNT, dtype=np.float32)
        for i, adr in enumerate(self._arm_qpos_adr):
            out[i] = float(self.data.qpos[adr])
        avg_gap = 0.5 * (
            float(self.data.qpos[self._left_jaw_qpos_adr])
            + float(self.data.qpos[self._right_jaw_qpos_adr])
        )
        open_frac = (avg_gap - JAW_MIN_HALF_GAP) / JAW_OPEN_EXTRA_HALF_GAP
        out[5] = max(
            float(SO101_LIMITS[5, 0]),
            min(float(SO101_LIMITS[5, 1]), GRIPPER_CLOSED + open_frac * (GRIPPER_OPEN - GRIPPER_CLOSED)),
        )
        return out

    def get_jaw_half_gap(self) -> float:
        return 0.5 * (
            float(self.data.qpos[self._left_jaw_qpos_adr])
            + float(self.data.qpos[self._right_jaw_qpos_adr])
        )

    def get_object_pos_three(self, obj_id: str) -> Tuple[float, float, float]:
        q_adr = self._obj_qpos_adr[obj_id]
        p = self.data.qpos[q_adr : q_adr + 3]
        return (float(p[0]), float(p[2]), float(-p[1]))

    def get_destination_point_three(self) -> Tuple[float, float, float]:
        if self.config.destination_object_id:
            bx, by, bz = self.get_object_pos_three(self.config.destination_object_id)
            base_meta = next(m for m in self.config.objects if m.obj_id == self.config.destination_object_id)
            tgt_meta = next(m for m in self.config.objects if m.obj_id == self.config.target_object_id)
            return (bx, by + base_meta.half_height + tgt_meta.half_height, bz)
        if self.zones:
            z = self.zones[0]
            tgt_meta = next(m for m in self.config.objects if m.obj_id == self.config.target_object_id)
            return (z.position[0], tgt_meta.half_height, z.position[2])
        return (0.072, 0.014, 0.165)

    def set_goal_position(self, x: float, z: float) -> None:
        cx = max(-0.14, min(0.14, float(x)))
        cz = max(0.105, min(0.225, float(z)))
        if self.zones:
            self.zones[0].position = (cx, 0.001, cz)
            self._sync_goal_pad_visual()
            mujoco.mj_forward(self.model, self.data)
        elif self.config.destination_object_id:
            meta = next(m for m in self.config.objects if m.obj_id == self.config.destination_object_id)
            self._set_free_body_pose(meta.obj_id, three_to_mj_pos(cx, meta.half_height, cz))
            mujoco.mj_forward(self.model, self.data)

    def set_object_pose(
        self,
        object_id: str,
        x: float,
        y: float,
        z: float,
        vx: float = 0.0,
        vy: float = 0.0,
        vz: float = 0.0,
        grabbed: bool = False,
    ) -> None:
        if object_id not in self._obj_qpos_adr:
            return
        meta = next((m for m in self.config.objects if m.obj_id == object_id), None)
        min_y = meta.half_height if meta else 0.014
        cx = max(-0.185, min(0.185, float(x)))
        cy = max(min_y, min(0.22, float(y)))
        cz = max(0.055, min(0.255, float(z)))
        mj_pos = three_to_mj_pos(cx, cy, cz)
        mj_vel = (0.0, 0.0, 0.0) if grabbed else three_to_mj_pos(vx, vy, vz)
        q_adr = self._obj_qpos_adr[object_id]
        cur_quat = tuple(float(v) for v in self.data.qpos[q_adr + 3 : q_adr + 7])
        self._set_free_body_pose(object_id, mj_pos, quat_wxyz=cur_quat, mj_linvel=mj_vel)
        self._grabbed_user_obj = object_id if grabbed else None
        mujoco.mj_forward(self.model, self.data)

    def step_action(self, target_joints: np.ndarray) -> None:
        target = clamp_joints(target_joints)
        tip_check = compute_fk_tip_three(target)
        if tip_check["y"] < 0.011:
            target = solve_so101_ik(
                tip_check["x"],
                0.011,
                tip_check["z"],
                desired_pitch=math.pi,
                wrist_roll=float(target[4]),
                gripper=float(target[5]),
            )

        max_delta = MAX_ARM_SPEED * CONTROL_DT
        delta = np.clip(target - self._cmd_joints, -max_delta, max_delta)
        next_cmd = clamp_joints(self._cmd_joints + delta)

        start_arm = self._cmd_joints[:5].copy()
        end_arm = next_cmd[:5].copy()
        start_gap = compute_jaw_half_gap(float(self._cmd_joints[5]))
        end_gap = compute_jaw_half_gap(float(next_cmd[5]))

        for s in range(1, SUBSTEPS_PER_CONTROL + 1):
            alpha = s / float(SUBSTEPS_PER_CONTROL)
            interp_arm = start_arm + alpha * (end_arm - start_arm)
            interp_gap = start_gap + alpha * (end_gap - start_gap)
            self.data.ctrl[0:5] = interp_arm
            self.data.ctrl[5] = interp_gap
            self.data.ctrl[6] = interp_gap
            if self._grabbed_user_obj is not None:
                v_adr = self._obj_qvel_adr[self._grabbed_user_obj]
                self.data.qvel[v_adr : v_adr + 6] = 0.0
            mujoco.mj_step(self.model, self.data)

        self._cmd_joints = next_cmd
        self._gripper_cmd = float(next_cmd[5])
        self.step_count += 1

    def step_idle(self) -> None:
        if self._grabbed_user_obj is not None:
            v_adr = self._obj_qvel_adr[self._grabbed_user_obj]
            self.data.qvel[v_adr : v_adr + 6] = 0.0
        for _ in range(SUBSTEPS_PER_CONTROL):
            mujoco.mj_step(self.model, self.data)

    def detect_grasped_object_id(self) -> Optional[str]:
        left_hits = set()
        right_hits = set()
        for c_idx in range(int(self.data.ncon)):
            con = self.data.contact[c_idx]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 == self._left_jaw_geom_id:
                left_hits.add(g2)
            elif g2 == self._left_jaw_geom_id:
                left_hits.add(g1)
            if g1 == self._right_jaw_geom_id:
                right_hits.add(g2)
            elif g2 == self._right_jaw_geom_id:
                right_hits.add(g1)
        both = left_hits.intersection(right_hits)
        for meta in self.config.objects:
            if self._obj_geom_ids[meta.obj_id] in both:
                return meta.obj_id
        return None

    def evaluate_goal(self) -> Tuple[bool, float]:
        tgt_id = self.config.target_object_id
        tx, ty, tz = self.get_object_pos_three(tgt_id)
        dx_pt, dy_pt, dz_pt = self.get_destination_point_three()
        grasped_id = self.detect_grasped_object_id()
        is_held = grasped_id == tgt_id

        if self.task_kind == "stack" and self.config.destination_object_id:
            bx, by, bz = self.get_object_pos_three(self.config.destination_object_id)
            horiz = math.hypot(tx - bx, tz - bz)
            vert = abs(ty - dy_pt)
            dist = math.hypot(horiz, vert)
            success = (not is_held) and horiz < 0.024 and ty > by + 0.018 and vert < 0.012
            return success, dist

        horiz = math.hypot(tx - dx_pt, tz - dz_pt)
        if self.task_kind == "push":
            tol = self.zones[0].radius * 1.05 if self.zones else 0.046
            success = horiz <= tol and ty < 0.028
            return success, horiz

        tol = self.zones[0].radius * 1.04 if self.zones else 0.044
        success = (not is_held) and horiz <= tol and ty < 0.028
        return success, horiz

    def get_bench_state(self) -> Dict[str, object]:
        self._sync_goal_pad_visual()
        mujoco.mj_forward(self.model, self.data)
        joints = self.get_joints()
        grasped_id = self.detect_grasped_object_id()
        success, goal_dist = self.evaluate_goal()
        tip_mj = self.data.site_xpos[self._tip_site_id]
        tip_three = mj_to_three_pos(tip_mj)

        objects_payload = []
        for meta in self.config.objects:
            q_adr = self._obj_qpos_adr[meta.obj_id]
            v_adr = self._obj_qvel_adr[meta.obj_id]
            pos = mj_to_three_pos(self.data.qpos[q_adr : q_adr + 3])
            quat = mj_to_three_quat(self.data.qpos[q_adr + 3 : q_adr + 7])
            vel = mj_to_three_pos(self.data.qvel[v_adr : v_adr + 3])
            objects_payload.append(
                {
                    "id": meta.obj_id,
                    "label": meta.label,
                    "shape": meta.shape,
                    "color": meta.color,
                    "size": meta.size,
                    "position": pos,
                    "quaternion": quat,
                    "velocity": vel,
                    "grasped": grasped_id == meta.obj_id,
                }
            )

        zones_payload = [
            {
                "id": z.zone_id,
                "label": z.label,
                "color": z.color,
                "position": {"x": z.position[0], "y": z.position[1], "z": z.position[2]},
                "radius": z.radius,
            }
            for z in self.zones
        ]

        return {
            "joints": [float(v) for v in joints],
            "jawHalfGap": float(self.get_jaw_half_gap()),
            "objects": objects_payload,
            "zones": zones_payload,
            "success": bool(success),
            "goalDistance": float(round(goal_dist, 4)),
            "tipPosition": tip_three,
            "graspedObjectId": grasped_id,
        }

    def render_dual_cameras(self) -> Tuple[np.ndarray, np.ndarray]:
        self._sync_goal_pad_visual()
        mujoco.mj_forward(self.model, self.data)
        overhead = self.renderer.render_camera(self.data, "overhead_cam")
        wrist = self.renderer.render_camera(self.data, "wrist_cam")
        return overhead, wrist

    def render_goal_observation(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        saved_qpos = self.data.qpos.copy()
        saved_qvel = self.data.qvel.copy()
        saved_ctrl = self.data.ctrl.copy()
        saved_cmd = self._cmd_joints.copy()
        saved_grip = self._gripper_cmd
        try:
            dest_x, dest_y, dest_z = self.get_destination_point_three()
            self._set_free_body_pose(
                self.config.target_object_id,
                three_to_mj_pos(dest_x, dest_y, dest_z),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            )
            self.set_joints_immediate(HOME_JOINTS)
            self._sync_goal_pad_visual()
            mujoco.mj_forward(self.model, self.data)
            g_over = self.renderer.render_camera(self.data, "overhead_cam")
            g_wrist = self.renderer.render_camera(self.data, "wrist_cam")
            return g_over, g_wrist, HOME_JOINTS.copy()
        finally:
            self.data.qpos[:] = saved_qpos
            self.data.qvel[:] = saved_qvel
            self.data.ctrl[:] = saved_ctrl
            self._cmd_joints = saved_cmd
            self._gripper_cmd = saved_grip
            self._sync_goal_pad_visual()
            mujoco.mj_forward(self.model, self.data)

    def close(self) -> None:
        if self._owns_renderer:
            self.renderer.close()


def _compute_push_wrist_roll(
    x: float, z: float, ux: float, uz: float, prev_roll: Optional[float] = None
) -> float:
    pan = math.atan2(x, max(0.055, z))
    roll = pan + math.atan2(ux, -uz)
    while roll > math.pi:
        roll -= 2.0 * math.pi
    while roll < -math.pi:
        roll += 2.0 * math.pi
    if prev_roll is not None:
        candidates = [r for r in (roll, roll + math.pi, roll - math.pi) if -2.65 <= r <= 2.75]
        return min(candidates, key=lambda r: abs(r - prev_roll)) if candidates else roll
    if roll > 0.75 * math.pi:
        roll -= math.pi
    if roll < -0.75 * math.pi:
        roll += math.pi
    return roll


def _run_smooth_segment(
    env: MuJoCoSO101Env,
    start_joints: np.ndarray,
    end_joints: np.ndarray,
    num_steps: int,
    gripper_cmd: float,
    over_list: List[np.ndarray],
    wrist_list: List[np.ndarray],
    state_list: List[np.ndarray],
    action_list: List[np.ndarray],
    capture_images: bool,
) -> np.ndarray:
    s_q = clamp_joints(start_joints)
    e_q = clamp_joints(end_joints)
    last_q = s_q.copy()
    for step_idx in range(1, num_steps + 1):
        t = step_idx / float(num_steps)
        smooth_t = 0.5 - 0.5 * math.cos(math.pi * t)
        cmd = s_q + smooth_t * (e_q - s_q)
        cmd[5] = float(gripper_cmd)
        cmd = clamp_joints(cmd)

        cur_q = env.get_joints()
        if capture_images:
            ov, wr = env.render_dual_cameras()
            over_list.append(ov)
            wrist_list.append(wr)
        state_list.append(cur_q)
        env.step_action(cmd)
        action_list.append(cmd.copy())
        last_q = cmd
    return last_q


def _run_waypoint_record(
    env: MuJoCoSO101Env,
    target_joints: np.ndarray,
    max_steps: int,
    min_steps: int,
    settle_tol: float,
    over_list: List[np.ndarray],
    wrist_list: List[np.ndarray],
    state_list: List[np.ndarray],
    action_list: List[np.ndarray],
    capture_images: bool,
) -> None:
    tgt = clamp_joints(target_joints)
    for step_idx in range(max_steps):
        cur_q = env.get_joints()
        if capture_images:
            ov, wr = env.render_dual_cameras()
            over_list.append(ov)
            wrist_list.append(wr)
        state_list.append(cur_q)
        env.step_action(tgt)
        nxt_q = env.get_joints()
        act = env._cmd_joints.copy()
        act[5] = float(tgt[5])
        action_list.append(act)
        arm_err = float(np.max(np.abs(tgt[:5] - nxt_q[:5])))
        if arm_err < settle_tol and step_idx + 1 >= min_steps:
            break


def collect_expert_episode(
    env: MuJoCoSO101Env,
    randomize: bool = True,
    jitter_scale: float = 1.0,
    preserve_current_state: bool = False,
    capture_images: bool = True,
) -> Dict[str, object]:
    if not preserve_current_state:
        env.reset(randomize=randomize, jitter_scale=jitter_scale)

    goal_over, goal_wrist, goal_state = env.render_goal_observation()
    over_list: List[np.ndarray] = []
    wrist_list: List[np.ndarray] = []
    state_list: List[np.ndarray] = []
    action_list: List[np.ndarray] = []

    tgt_id = env.config.target_object_id
    tgt_meta = next(m for m in env.config.objects if m.obj_id == tgt_id)

    if env.task_kind == "push":
        tx, ty, tz = env.get_object_pos_three(tgt_id)
        dx_pt, _, dz_pt = env.get_destination_point_three()
        dx0, dz0 = dx_pt - tx, dz_pt - tz
        dist0 = max(0.001, math.hypot(dx0, dz0))
        ux0, uz0 = dx0 / dist0, dz0 / dist0
        push_grip = 0.22
        bx = max(-0.155, min(0.155, tx - ux0 * 0.036))
        bz = max(0.09, min(0.235, tz - uz0 * 0.036))
        cur_roll = _compute_push_wrist_roll(bx, bz, ux0, uz0)

        _run_waypoint_record(
            env,
            solve_so101_ik(bx, 0.074, bz, math.pi, cur_roll, push_grip),
            12,
            3,
            0.02,
            over_list,
            wrist_list,
            state_list,
            action_list,
            capture_images,
        )
        _run_waypoint_record(
            env,
            solve_so101_ik(bx, 0.015, bz, math.pi, cur_roll, push_grip),
            10,
            2,
            0.02,
            over_list,
            wrist_list,
            state_list,
            action_list,
            capture_images,
        )

        for _ in range(14):
            cx, _, cz = env.get_object_pos_three(tgt_id)
            dx, dz = dx_pt - cx, dz_pt - cz
            rem = math.hypot(dx, dz)
            if rem < 0.012:
                break
            ux, uz = dx / rem, dz / rem
            adv = min(rem, 0.016)
            tx_cmd = max(-0.15, min(0.15, cx + ux * (adv - 0.008)))
            tz_cmd = max(0.09, min(0.235, cz + uz * (adv - 0.008)))
            cur_roll = _compute_push_wrist_roll(tx_cmd, tz_cmd, ux, uz, cur_roll)
            _run_waypoint_record(
                env,
                solve_so101_ik(tx_cmd, 0.015, tz_cmd, math.pi, cur_roll, push_grip),
                4,
                2,
                0.025,
                over_list,
                wrist_list,
                state_list,
                action_list,
                capture_images,
            )

        ex, _, ez = env.get_object_pos_three(tgt_id)
        _run_waypoint_record(
            env,
            solve_so101_ik(ex, 0.084, ez, math.pi, cur_roll, GRIPPER_OPEN),
            8,
            3,
            0.025,
            over_list,
            wrist_list,
            state_list,
            action_list,
            capture_images,
        )
    else:
        is_stack = env.task_kind == "stack"
        tx, ty, tz = env.get_object_pos_three(tgt_id)
        dx_pt, dy_pt, dz_pt = env.get_destination_point_three()
        hover_y = 0.096 if is_stack else 0.086
        grasp_y = max(0.013, ty + 0.002)
        place_y = dy_pt + 0.005 if is_stack else tgt_meta.half_height + 0.004
        already_grasped = env.detect_grasped_object_id() == tgt_id

        q_hover_src_open = solve_so101_ik(tx, hover_y, tz, math.pi, 0.0, GRIPPER_OPEN)
        q_grasp_open = solve_so101_ik(tx, grasp_y, tz, math.pi, 0.0, GRIPPER_OPEN)
        q_grasp_closed = solve_so101_ik(tx, grasp_y, tz, math.pi, 0.0, GRIPPER_CLOSED)
        q_hover_src_closed = solve_so101_ik(tx, hover_y, tz, math.pi, 0.0, GRIPPER_CLOSED)
        q_hover_dst_closed = solve_so101_ik(dx_pt, hover_y, dz_pt, math.pi, 0.0, GRIPPER_CLOSED)
        q_place_closed = solve_so101_ik(dx_pt, place_y, dz_pt, math.pi, 0.0, GRIPPER_CLOSED)
        q_place_open = solve_so101_ik(dx_pt, place_y + 0.004, dz_pt, math.pi, 0.0, GRIPPER_OPEN)
        q_hover_dst_open = solve_so101_ik(dx_pt, hover_y, dz_pt, math.pi, 0.0, GRIPPER_OPEN)

        cur_anchor = env.get_joints()
        if not already_grasped:
            cur_anchor = _run_smooth_segment(
                env, cur_anchor, q_hover_src_open, 10, GRIPPER_OPEN,
                over_list, wrist_list, state_list, action_list, capture_images,
            )
            cur_anchor = _run_smooth_segment(
                env, cur_anchor, q_grasp_open, 9, GRIPPER_OPEN,
                over_list, wrist_list, state_list, action_list, capture_images,
            )
            cur_anchor = _run_smooth_segment(
                env, q_grasp_closed, q_grasp_closed, 7, GRIPPER_CLOSED,
                over_list, wrist_list, state_list, action_list, capture_images,
            )

        cur_anchor = _run_smooth_segment(
            env, cur_anchor, q_hover_src_closed, 9, GRIPPER_CLOSED,
            over_list, wrist_list, state_list, action_list, capture_images,
        )
        cur_anchor = _run_smooth_segment(
            env, cur_anchor, q_hover_dst_closed, 12, GRIPPER_CLOSED,
            over_list, wrist_list, state_list, action_list, capture_images,
        )
        cur_anchor = _run_smooth_segment(
            env, cur_anchor, q_place_closed, 9, GRIPPER_CLOSED,
            over_list, wrist_list, state_list, action_list, capture_images,
        )
        cur_anchor = _run_smooth_segment(
            env, q_place_open, q_place_open, 5, GRIPPER_OPEN,
            over_list, wrist_list, state_list, action_list, capture_images,
        )
        _run_smooth_segment(
            env, cur_anchor, q_hover_dst_open, 7, GRIPPER_OPEN,
            over_list, wrist_list, state_list, action_list, capture_images,
        )

    success, goal_dist = env.evaluate_goal()
    return {
        "task_kind": env.task_kind,
        "success": bool(success),
        "goal_distance": float(goal_dist),
        "overhead": np.stack(over_list, axis=0) if over_list else np.zeros((0, OBS_SIZE, OBS_SIZE, 3), dtype=np.uint8),
        "wrist": np.stack(wrist_list, axis=0) if wrist_list else np.zeros((0, OBS_SIZE, OBS_SIZE, 3), dtype=np.uint8),
        "states": np.stack(state_list, axis=0).astype(np.float32) if state_list else np.zeros((0, JOINT_COUNT), dtype=np.float32),
        "actions": np.stack(action_list, axis=0).astype(np.float32) if action_list else np.zeros((0, JOINT_COUNT), dtype=np.float32),
        "goal_overhead": goal_over,
        "goal_wrist": goal_wrist,
        "goal_state": goal_state.astype(np.float32),
    }
