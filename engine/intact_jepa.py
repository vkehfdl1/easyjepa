from __future__ import annotations

import copy
import math
import pathlib
import sys
import time
from typing import Callable, Dict, List, Literal, Optional, Tuple

ROOT_DIR = str(pathlib.Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.mujoco_env import (
    GRIPPER_OPEN,
    JOINT_COUNT,
    OBS_SIZE,
    denormalize_joints,
    normalize_joints,
    rgb_array_to_png_data_url,
    solve_so101_ik,
)

LATENT_DIM = 128
ACTION_CHUNK_SIZE = 8
EMA_TAU = 0.96

RegularizerMode = Literal["sadl", "sigreg", "vanilla"]
ControlMode = Literal["intact", "cem"]

HEATMAP_X_MIN = -0.175
HEATMAP_X_MAX = 0.175
HEATMAP_Z_MIN = 0.065
HEATMAP_Z_MAX = 0.255
HEATMAP_Y_HEIGHT = 0.042
HEATMAP_GRID_SIZE = 5


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class ResConvBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(8, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.silu(self.gn1(self.conv1(x)))
        out = self.gn2(self.conv2(out))
        return F.silu(x + out)


class CoordConvSpatialVisualStem(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(5, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.down1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.res1 = ResConvBlock(64)
        self.kp16 = nn.Conv2d(64, 32, kernel_size=1)
        self.log_temp16 = nn.Parameter(torch.full((1, 32, 1), math.log(8.0)))

        self.down2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.res2 = ResConvBlock(64)
        self.kp8 = nn.Conv2d(64, 32, kernel_size=1)
        self.log_temp8 = nn.Parameter(torch.full((1, 32, 1), math.log(6.0)))

        self.down3 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.spatial_proj = nn.Sequential(
            nn.Linear(32 * 4 * 4, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )

        coords64 = torch.linspace(-1.0, 1.0, OBS_SIZE)
        cy64, cx64 = torch.meshgrid(coords64, coords64, indexing="ij")
        self.register_buffer("coord_map", torch.stack([cx64, cy64], dim=0).unsqueeze(0))

        g16_x, g16_y = self._make_grid(16)
        g8_x, g8_y = self._make_grid(8)
        self.register_buffer("g16_x", g16_x)
        self.register_buffer("g16_y", g16_y)
        self.register_buffer("g8_x", g8_x)
        self.register_buffer("g8_y", g8_y)

    @staticmethod
    def _make_grid(side: int) -> Tuple[torch.Tensor, torch.Tensor]:
        coords = torch.linspace(-1.0, 1.0, side)
        gy, gx = torch.meshgrid(coords, coords, indexing="ij")
        return gx.reshape(1, 1, side * side), gy.reshape(1, 1, side * side)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        b = img.shape[0]
        coords = self.coord_map.expand(b, -1, -1, -1)
        x = torch.cat([img, coords], dim=1)
        x = self.stem(x)
        f16 = self.res1(self.down1(x))
        f8 = self.res2(self.down2(f16))
        f4 = self.down3(f8)

        logits16 = self.kp16(f16).reshape(b, 32, 256)
        temp16 = self.log_temp16.clamp(-1.0, 3.5).exp()
        w16 = F.softmax(logits16 * temp16, dim=-1)
        ex16 = (w16 * self.g16_x).sum(dim=-1)
        ey16 = (w16 * self.g16_y).sum(dim=-1)

        logits8 = self.kp8(f8).reshape(b, 32, 64)
        temp8 = self.log_temp8.clamp(-1.0, 3.5).exp()
        w8 = F.softmax(logits8 * temp8, dim=-1)
        ex8 = (w8 * self.g8_x).sum(dim=-1)
        ey8 = (w8 * self.g8_y).sum(dim=-1)

        grid4 = self.spatial_proj(f4.reshape(b, 32 * 16))
        return torch.cat([ex16, ey16, ex8, ey8, grid4], dim=-1)


class DualCamProprioEncoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.visual = CoordConvSpatialVisualStem()
        self.proprio = nn.Sequential(
            nn.Linear(JOINT_COUNT, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(288 * 2 + 64, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Linear(384, latent_dim),
        )

    def forward(
        self, overhead: torch.Tensor, wrist: torch.Tensor, state: torch.Tensor
    ) -> torch.Tensor:
        b = overhead.shape[0]
        imgs = torch.cat([overhead, wrist], dim=0)
        vis_all = self.visual(imgs)
        v_over, v_wrist = torch.split(vis_all, [b, b], dim=0)
        p = self.proprio(state)
        return self.fusion(torch.cat([v_over, v_wrist, p], dim=-1))


class BatchNormProjector(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 256)
        self.fc2 = nn.Linear(256, latent_dim)
        self.bn = nn.BatchNorm1d(latent_dim, momentum=0.2, eps=1e-5)

    def pre_bn(self, h: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(h)))

    def forward(self, h: torch.Tensor, batch_norm_no_track: bool = False) -> torch.Tensor:
        pre = self.pre_bn(h)
        if batch_norm_no_track and pre.shape[0] > 1:
            return F.batch_norm(
                pre,
                None,
                None,
                self.bn.weight,
                self.bn.bias,
                training=True,
                momentum=0.0,
                eps=1e-5,
            )
        return self.bn(pre)


class ForwardWorldModel(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + JOINT_COUNT, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, latent_dim),
        )
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return z + self.net(torch.cat([z, action], dim=-1))


class IntactActionChunkOperator(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        in_dim = latent_dim * 3 + JOINT_COUNT
        self.net = nn.Sequential(
            nn.Linear(in_dim, 384),
            nn.LayerNorm(384),
            nn.SiLU(),
            nn.Dropout(0.08),
            nn.Linear(384, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.06),
            nn.Linear(256, 192),
            nn.SiLU(),
            nn.Linear(192, ACTION_CHUNK_SIZE * JOINT_COUNT),
        )

    def forward(
        self, z: torch.Tensor, intent: torch.Tensor, prev_action: torch.Tensor
    ) -> torch.Tensor:
        bilinear = torch.tanh(0.5 * z) * torch.tanh(0.5 * intent)
        scaled_prev = 0.12 * prev_action
        feats = torch.cat([z, intent, bilinear, scaled_prev], dim=-1)
        raw = self.net(feats)
        chunk = 1.04 * torch.tanh(raw)
        return chunk.reshape(-1, ACTION_CHUNK_SIZE, JOINT_COUNT)


class DetachedOverheadDecoder(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 64 * 8 * 8)
        self.up1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 48, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.up2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(48, 32, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.up3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 3, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.fc(z.detach())).reshape(-1, 64, 8, 8)
        x = self.up1(x)
        x = self.up2(x)
        return torch.sigmoid(self.up3(x))


class DetachedJointProbe(nn.Module):
    def __init__(self, latent_dim: int = LATENT_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 96),
            nn.SiLU(),
            nn.Linear(96, JOINT_COUNT),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return 1.04 * torch.tanh(self.net(z.detach()))


class TemporalEnsembler:
    def __init__(self, horizon: int = ACTION_CHUNK_SIZE, decay: float = 0.25) -> None:
        self.horizon = horizon
        self.boundary_blend = decay
        self._queue: List[np.ndarray] = []
        self._last_action: Optional[np.ndarray] = None
        self._cached_future: List[List[float]] = []
        self._cached_energy: Optional[List[Dict[str, float]]] = None
        self._cached_imagined_b64: Optional[str] = None
        self._cached_latent_dist: float = 0.0
        self._cached_latency_ms: float = 0.0

    def reset(self) -> None:
        self._queue.clear()
        self._last_action = None
        self._cached_future = []
        self._cached_energy = None
        self._cached_imagined_b64 = None
        self._cached_latent_dist = 0.0
        self._cached_latency_ms = 0.0

    def has_pending(self) -> bool:
        return len(self._queue) > 0

    def load_chunk(
        self,
        action_chunk_rad: np.ndarray,
        future_joints: List[List[float]],
        latent_dist: float,
        latency_ms: float,
        energy_grid: Optional[List[Dict[str, float]]],
        imagined_b64: Optional[str],
    ) -> None:
        self._queue.clear()
        n = min(self.horizon, int(action_chunk_rad.shape[0]))
        for k in range(n):
            a = np.asarray(action_chunk_rad[k], dtype=np.float32).copy()
            if k == 0 and self._last_action is not None and self.boundary_blend > 0.0:
                a[:5] = self.boundary_blend * self._last_action[:5] + (1.0 - self.boundary_blend) * a[:5]
            raw_g = float(a[5])
            if raw_g < 0.19:
                a[5] = 0.08
            elif raw_g > 0.74:
                a[5] = 1.05
            self._queue.append(a)
        self._cached_future = future_joints
        self._cached_latent_dist = latent_dist
        self._cached_latency_ms = latency_ms
        if energy_grid is not None:
            self._cached_energy = energy_grid
        if imagined_b64 is not None:
            self._cached_imagined_b64 = imagined_b64

    def pop_action(self) -> Tuple[np.ndarray, List[List[float]]]:
        act = self._queue.pop(0)
        self._last_action = act.copy()
        if len(self._queue) >= 2:
            rem = [q.tolist() for q in self._queue[:: max(1, len(self._queue) // 4)]]
            if self._queue[-1].tolist() != rem[-1]:
                rem.append(self._queue[-1].tolist())
            return act, rem[:4]
        return act, self._cached_future

    def push_and_query(self, action_chunk_rad: np.ndarray) -> np.ndarray:
        self.load_chunk(action_chunk_rad, [], 0.0, 0.0, None, None)
        act, _ = self.pop_action()
        return act


def compute_covariance(x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=0, keepdim=True)
    denom = float(max(1, x.shape[0] - 1))
    return (xc.T @ xc) / denom


def compute_correlation(x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=0, keepdim=True)
    std = torch.sqrt(xc.pow(2).mean(dim=0, keepdim=True) + 1e-4)
    normed = xc / std
    denom = float(max(1, x.shape[0] - 1))
    return (normed.T @ normed) / denom


def compute_participation_ratio(cov: torch.Tensor) -> torch.Tensor:
    trace = torch.trace(cov)
    sq_norm = (cov * cov).sum()
    return (trace * trace) / (sq_norm + 1e-6)


def compute_off_diagonal_penalty(mat: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    d = float(mat.shape[0])
    off = mat * (1.0 - eye)
    return (off * off).sum() / max(1.0, d * (d - 1.0))


def compute_effective_rank(x: torch.Tensor) -> float:
    with torch.no_grad():
        x_cpu = x.detach().float().cpu()
        xc = x_cpu - x_cpu.mean(dim=0, keepdim=True)
        n = float(max(1, xc.shape[0] - 1))
        cov = (xc.T @ xc) / n
        eigvals = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        total = float(eigvals.sum().item())
        if total <= 1e-12:
            return 1.0
        probs = eigvals / total
        mask = probs > 1e-12
        entropy = float(-(probs[mask] * torch.log(probs[mask])).sum().item())
        return float(max(1.0, min(float(x.shape[1]), math.exp(entropy))))


def compute_sliced_sigreg(z: torch.Tensor, corr_z: torch.Tensor, eye: torch.Tensor) -> torch.Tensor:
    d = z.shape[1]
    dirs = torch.randn(d, 24, device=z.device, dtype=z.dtype)
    dirs = dirs / (dirs.norm(dim=0, keepdim=True) + 1e-6)
    proj = z @ dirs
    mean_pen = proj.mean(dim=0).pow(2).mean()
    std = torch.sqrt(proj.var(dim=0, unbiased=False) + 1e-4)
    var_pen = F.relu(1.0 - std).pow(2).mean() + 0.2 * (std - 1.0).pow(2).mean()
    ep_loss = torch.zeros((), device=z.device, dtype=z.dtype)
    for t in (0.5, 1.0, 1.5, 2.0):
        cos_m = torch.cos(t * proj).mean(dim=0)
        sin_m = torch.sin(t * proj).mean(dim=0)
        target_cf = math.exp(-0.5 * t * t)
        ep_loss = ep_loss + ((cos_m - target_cf).pow(2) + sin_m.pow(2)).mean()
    ep_loss = ep_loss * 0.25
    cov_pen = compute_off_diagonal_penalty(corr_z, eye)
    return mean_pen + var_pen + 0.5 * ep_loss + 4.0 * cov_pen


def _build_chunk_joint_weights(device: torch.device) -> torch.Tensor:
    step_w = np.array([1.5, 1.35, 1.2, 1.05, 0.95, 0.85, 0.78, 0.72], dtype=np.float32)
    joint_w = np.array([1.1, 1.1, 1.1, 1.0, 0.85, 1.65], dtype=np.float32)
    grid = np.outer(step_w, joint_w)
    grid = grid * (ACTION_CHUNK_SIZE * JOINT_COUNT / grid.sum())
    return torch.tensor(grid, dtype=torch.float32, device=device).reshape(1, ACTION_CHUNK_SIZE, JOINT_COUNT)


def _build_energy_grid_table(device: torch.device) -> Tuple[List[Tuple[float, float]], torch.Tensor]:
    coords: List[Tuple[float, float]] = []
    actions = np.zeros((HEATMAP_GRID_SIZE * HEATMAP_GRID_SIZE, JOINT_COUNT), dtype=np.float32)
    idx = 0
    for zi in range(HEATMAP_GRID_SIZE):
        z = HEATMAP_Z_MIN + (HEATMAP_Z_MAX - HEATMAP_Z_MIN) * zi / (HEATMAP_GRID_SIZE - 1)
        for xi in range(HEATMAP_GRID_SIZE):
            x = HEATMAP_X_MIN + (HEATMAP_X_MAX - HEATMAP_X_MIN) * xi / (HEATMAP_GRID_SIZE - 1)
            coords.append((round(x, 4), round(z, 4)))
            q_rad = solve_so101_ik(x, HEATMAP_Y_HEIGHT, z, math.pi, 0.0, GRIPPER_OPEN)
            actions[idx] = normalize_joints(q_rad)
            idx += 1
    return coords, torch.tensor(actions, dtype=torch.float32, device=device)


def _img_u8_to_chw_tensor(img_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(img_u8).to(device=device, dtype=torch.float32)
    if t.ndim == 3:
        return t.permute(2, 0, 1).unsqueeze(0) / 255.0
    return t.permute(0, 3, 1, 2) / 255.0


class IntactJepaPyTorchEngine:
    def __init__(self, regularizer: RegularizerMode = "sadl", device: Optional[torch.device] = None) -> None:
        self.device = device if device is not None else select_device()
        self.regularizer: RegularizerMode = regularizer
        self.metrics_history: List[Dict[str, object]] = []
        self.eval_success_rate: Optional[float] = None
        self.ready = False
        self.ensembler = TemporalEnsembler(horizon=ACTION_CHUNK_SIZE, decay=0.25)

        self._eye = torch.eye(LATENT_DIM, device=self.device, dtype=torch.float32)
        self._chunk_weights = _build_chunk_joint_weights(self.device)
        self._grid_coords, self._grid_actions = _build_energy_grid_table(self.device)

        self._cached_goal_ref_id: Optional[int] = None
        self._cached_goal_z: Optional[torch.Tensor] = None
        self._weights_version = 0

        self._build_modules()

    def _build_modules(self) -> None:
        self.encoder = DualCamProprioEncoder(LATENT_DIM).to(self.device)
        self.projector = BatchNormProjector(LATENT_DIM).to(self.device)
        self.target_encoder = copy.deepcopy(self.encoder).to(self.device)
        self.target_projector = copy.deepcopy(self.projector).to(self.device)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        for p in self.target_projector.parameters():
            p.requires_grad_(False)

        self.predictor = ForwardWorldModel(LATENT_DIM).to(self.device)
        self.intact = IntactActionChunkOperator(LATENT_DIM).to(self.device)
        self.decoder = DetachedOverheadDecoder(LATENT_DIM).to(self.device)
        self.joint_probe = DetachedJointProbe(LATENT_DIM).to(self.device)
        self._invalidate_goal_cache()

    def reset(self, regularizer: Optional[RegularizerMode] = None) -> None:
        if regularizer is not None:
            self.regularizer = regularizer
        self._build_modules()
        self.metrics_history = []
        self.eval_success_rate = None
        self.ready = False
        self.ensembler.reset()
        self._weights_version += 1

    def reset_rollout_state(self) -> None:
        self.ensembler.reset()

    def _invalidate_goal_cache(self) -> None:
        self._cached_goal_ref_id = None
        self._cached_goal_z = None

    def parameter_count(self) -> int:
        modules = (
            self.encoder,
            self.projector,
            self.predictor,
            self.intact,
            self.decoder,
            self.joint_probe,
        )
        return int(sum(p.numel() for m in modules for p in m.parameters()))

    def get_summary(self) -> Dict[str, object]:
        latest = self.metrics_history[-1] if self.metrics_history else None
        out: Dict[str, object] = {
            "ready": bool(self.ready),
            "regularizer": self.regularizer,
            "parameterCount": self.parameter_count(),
            "trainedEpochs": len(self.metrics_history),
            "device": str(self.device),
            "latestMetrics": latest,
        }
        if self.eval_success_rate is not None:
            out["evalSuccessRate"] = round(float(self.eval_success_rate), 4)
        return out

    @torch.no_grad()
    def _update_ema(self) -> None:
        for tp, sp in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            tp.data.mul_(EMA_TAU).add_(sp.data, alpha=1.0 - EMA_TAU)
        for tp, sp in zip(self.target_projector.parameters(), self.projector.parameters()):
            tp.data.mul_(EMA_TAU).add_(sp.data, alpha=1.0 - EMA_TAU)
        self.target_projector.bn.running_mean.mul_(0.85).add_(self.projector.bn.running_mean, alpha=0.15)
        self.target_projector.bn.running_var.mul_(0.85).add_(self.projector.bn.running_var, alpha=0.15)

    @torch.no_grad()
    def _hard_sync_target(self) -> None:
        self.target_encoder.load_state_dict(self.encoder.state_dict())
        self.target_projector.load_state_dict(self.projector.state_dict())

    def _compute_regularizer_loss(self, h: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        cov_h = compute_covariance(h)
        cov_z = compute_covariance(z)
        corr_z = compute_correlation(z)

        if self.regularizer == "sadl":
            corr_h = compute_correlation(h)
            pr_h = compute_participation_ratio(cov_h) / float(LATENT_DIM)
            pr_z = compute_participation_ratio(cov_z) / float(LATENT_DIM)
            std_h = torch.sqrt(h.var(dim=0, unbiased=False) + 1e-4)
            std_z = torch.sqrt(z.var(dim=0, unbiased=False) + 1e-4)

            demand_std = torch.maximum(std_z.detach(), torch.ones_like(std_h))
            dim_deficit = F.relu(demand_std - std_h).pow(2).mean()
            demand_spec = torch.maximum(pr_z.detach(), torch.tensor(0.48, device=self.device))
            spec_deficit = F.relu(demand_spec - pr_h).pow(2)
            h_decor = compute_off_diagonal_penalty(corr_h, self._eye)
            z_sigreg = compute_sliced_sigreg(z, corr_z, self._eye)
            return 1.4 * dim_deficit + 3.8 * spec_deficit + 7.5 * h_decor + 0.5 * z_sigreg

        if self.regularizer == "sigreg":
            z_sigreg = compute_sliced_sigreg(z, corr_z, self._eye)
            h_shrink = 0.09 * h.pow(2).mean()
            readout_decay = 0.03 * self.encoder.fusion[-1].weight.pow(2).mean()
            return 0.95 * z_sigreg + h_shrink + readout_decay

        h_shrink = 0.85 * h.pow(2).mean()
        z_shrink = 0.16 * z.pow(2).mean()
        fus_decay = 0.25 * self.encoder.fusion[-1].weight.pow(2).mean()
        proj_decay = 0.10 * self.projector.fc1.weight.pow(2).mean()
        return h_shrink + z_shrink + fus_decay + proj_decay

    def _pack_episodes(
        self,
        episodes: List[Dict[str, object]],
        episode_weights: Optional[List[int]] = None,
    ) -> Dict[str, np.ndarray]:
        over_list: List[np.ndarray] = []
        wrist_list: List[np.ndarray] = []
        state_list: List[np.ndarray] = []
        next_idx_list: List[int] = []
        next2_idx_list: List[int] = []
        prev_action_list: List[np.ndarray] = []
        chunk_list: List[np.ndarray] = []
        ep_id_list: List[int] = []
        goal_over_list: List[np.ndarray] = []
        goal_wrist_list: List[np.ndarray] = []
        goal_state_list: List[np.ndarray] = []
        pool_list: List[int] = []

        cursor = 0
        for ep_i, ep in enumerate(episodes):
            states_rad = np.asarray(ep["states"], dtype=np.float32)
            actions_rad = np.asarray(ep["actions"], dtype=np.float32)
            over_u8 = np.asarray(ep["overhead"], dtype=np.uint8)
            wrist_u8 = np.asarray(ep["wrist"], dtype=np.uint8)
            n = len(states_rad)
            if n < 3 or len(over_u8) != n:
                continue

            ep_idx = len(goal_over_list)
            goal_over_list.append(np.asarray(ep["goal_overhead"], dtype=np.uint8))
            goal_wrist_list.append(np.asarray(ep["goal_wrist"], dtype=np.uint8))
            goal_state_list.append(normalize_joints(np.asarray(ep["goal_state"], dtype=np.float32)))

            norm_states = np.stack([normalize_joints(s) for s in states_rad], axis=0)
            norm_actions = np.stack([normalize_joints(a) for a in actions_rad], axis=0)
            weight = episode_weights[ep_i] if episode_weights and ep_i < len(episode_weights) else 1

            over_list.append(over_u8)
            wrist_list.append(wrist_u8)
            state_list.append(norm_states)

            for i in range(n):
                g_idx = cursor + i
                next_idx_list.append(cursor + min(i + 1, n - 1))
                next2_idx_list.append(cursor + min(i + 2, n - 1))
                prev_a = norm_actions[i - 1] if i > 0 else norm_states[i]
                prev_action_list.append(prev_a)
                chunk = np.stack(
                    [norm_actions[min(i + k, n - 1)] for k in range(ACTION_CHUNK_SIZE)],
                    axis=0,
                )
                chunk_list.append(chunk)
                ep_id_list.append(ep_idx)
                for _ in range(weight):
                    pool_list.append(g_idx)

            cursor += n

        if cursor == 0:
            raise ValueError("No usable episodes for training.")

        return {
            "overhead": np.concatenate(over_list, axis=0),
            "wrist": np.concatenate(wrist_list, axis=0),
            "states": np.concatenate(state_list, axis=0).astype(np.float32),
            "next_idx": np.asarray(next_idx_list, dtype=np.int64),
            "next2_idx": np.asarray(next2_idx_list, dtype=np.int64),
            "prev_actions": np.stack(prev_action_list, axis=0).astype(np.float32),
            "action_chunks": np.stack(chunk_list, axis=0).astype(np.float32),
            "ep_ids": np.asarray(ep_id_list, dtype=np.int64),
            "goal_overhead": np.stack(goal_over_list, axis=0),
            "goal_wrist": np.stack(goal_wrist_list, axis=0),
            "goal_states": np.stack(goal_state_list, axis=0).astype(np.float32),
            "sample_pool": np.asarray(pool_list, dtype=np.int64),
        }

    @torch.no_grad()
    def _calibrate_bn_and_evaluate_rank(
        self,
        packed: Dict[str, np.ndarray],
        update_bn: bool = False,
        max_samples: int = 512,
    ) -> Dict[str, object]:
        self.encoder.eval()
        self.projector.eval()
        n = len(packed["states"])
        count = min(n, max_samples)
        indices = np.linspace(0, n - 1, count, dtype=np.int64)

        h_chunks: List[torch.Tensor] = []
        pre_bn_chunks: List[torch.Tensor] = []
        z_chunks: List[torch.Tensor] = []

        for start in range(0, count, 128):
            idx = indices[start : start + 128]
            ov = _img_u8_to_chw_tensor(packed["overhead"][idx], self.device)
            wr = _img_u8_to_chw_tensor(packed["wrist"][idx], self.device)
            st = torch.from_numpy(packed["states"][idx]).to(self.device)
            h = self.encoder(ov, wr, st)
            h_chunks.append(h)
            if update_bn:
                pre_bn_chunks.append(self.projector.pre_bn(h))
            else:
                z_chunks.append(self.projector(h))

        h_all = torch.cat(h_chunks, dim=0)
        if update_bn:
            pre_all = torch.cat(pre_bn_chunks, dim=0)
            mean = pre_all.mean(dim=0)
            var = pre_all.var(dim=0, unbiased=False).clamp_min(1e-2)
            self.projector.bn.running_mean.copy_(mean)
            self.projector.bn.running_var.copy_(var)
            self._hard_sync_target()
            z_all = self.projector(h_all)
        else:
            z_all = torch.cat(z_chunks, dim=0)

        enc_rank = compute_effective_rank(h_all)
        proj_rank = compute_effective_rank(z_all)
        pr_h = float((compute_participation_ratio(compute_covariance(h_all)) / float(LATENT_DIM)).item())
        pr_z = float((compute_participation_ratio(compute_covariance(z_all)) / float(LATENT_DIM)).item())
        supply = max(0.0, min(1.0, pr_h))
        demand = max(0.0, min(1.0, max(pr_z, 0.55)))
        deficit = max(0.0, demand - supply)

        return {
            "encoderRank": round(enc_rank, 2),
            "projectorRank": round(proj_rank, 2),
            "encoderSupply": round(supply, 4),
            "projectorDemand": round(demand, 4),
            "sadlDeficit": round(deficit, 4),
            "collapseWarning": bool(enc_rank < 20.0),
        }

    @torch.no_grad()
    def _precompute_frozen_latents(self, packed: Dict[str, np.ndarray]) -> Dict[str, torch.Tensor]:
        self.encoder.eval()
        self.projector.eval()
        self.target_encoder.eval()
        self.target_projector.eval()

        n = len(packed["states"])
        z_chunks: List[torch.Tensor] = []
        for start in range(0, n, 128):
            sl = slice(start, min(n, start + 128))
            ov = _img_u8_to_chw_tensor(packed["overhead"][sl], self.device)
            wr = _img_u8_to_chw_tensor(packed["wrist"][sl], self.device)
            st = torch.from_numpy(packed["states"][sl]).to(self.device)
            z_chunks.append(self.projector(self.encoder(ov, wr, st)))
        z_all = torch.cat(z_chunks, dim=0)

        n_goals = len(packed["goal_states"])
        g_chunks: List[torch.Tensor] = []
        for start in range(0, n_goals, 64):
            sl = slice(start, min(n_goals, start + 64))
            gov = _img_u8_to_chw_tensor(packed["goal_overhead"][sl], self.device)
            gwr = _img_u8_to_chw_tensor(packed["goal_wrist"][sl], self.device)
            gst = torch.from_numpy(packed["goal_states"][sl]).to(self.device)
            g_chunks.append(self.target_projector(self.target_encoder(gov, gwr, gst)))
        z_goals = torch.cat(g_chunks, dim=0)

        return {
            "z_all": z_all,
            "z_goals": z_goals,
            "next_idx": torch.from_numpy(packed["next_idx"]).to(self.device),
            "next2_idx": torch.from_numpy(packed["next2_idx"]).to(self.device),
            "ep_ids": torch.from_numpy(packed["ep_ids"]).to(self.device),
            "states": torch.from_numpy(packed["states"]).to(self.device),
            "prev_actions": torch.from_numpy(packed["prev_actions"]).to(self.device),
            "action_chunks": torch.from_numpy(packed["action_chunks"]).to(self.device),
        }

    def train_episodes(
        self,
        episodes: List[Dict[str, object]],
        epochs: int = 44,
        batch_size: int = 128,
        fresh: bool = True,
        episode_weights: Optional[List[int]] = None,
        on_epoch: Optional[Callable[[Dict[str, object], float], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ) -> List[Dict[str, object]]:
        if fresh:
            self.reset(self.regularizer)
        self._invalidate_goal_cache()

        packed = self._pack_episodes(episodes, episode_weights=episode_weights)
        pool = packed["sample_pool"]
        n_total = len(packed["states"])
        eff_batch = min(batch_size, max(32, n_total))

        stage1_ratio = 0.62 if fresh else 0.25
        stage1_epochs = max(1, min(epochs - 1, int(round(epochs * stage1_ratio))))
        stage2_epochs = max(0, epochs - stage1_epochs)
        stage1_steps = max(8, min(32, int(math.ceil(n_total / float(eff_batch)))))
        stage2_steps = max(28, min(72, int(math.ceil(n_total / float(eff_batch))) * 2))

        all_params = (
            list(self.encoder.parameters())
            + list(self.projector.parameters())
            + list(self.predictor.parameters())
            + list(self.intact.parameters())
            + list(self.decoder.parameters())
            + list(self.joint_probe.parameters())
        )
        opt_s1 = torch.optim.AdamW(all_params, lr=(1.8e-3 if fresh else 3.5e-4), weight_decay=1e-4)

        start_epoch = len(self.metrics_history)
        rng = np.random.default_rng()
        stage1_done = False

        for ep in range(1, stage1_epochs + 1):
            if should_stop and should_stop():
                break

            self.encoder.train()
            self.projector.train()
            self.predictor.train()
            self.intact.train()
            self.decoder.train()
            self.joint_probe.train()
            self.target_encoder.eval()
            self.target_projector.eval()

            with torch.no_grad():
                g_chunks = []
                n_goals = len(packed["goal_states"])
                for gs in range(0, n_goals, 64):
                    sl = slice(gs, min(n_goals, gs + 64))
                    gov = _img_u8_to_chw_tensor(packed["goal_overhead"][sl], self.device)
                    gwr = _img_u8_to_chw_tensor(packed["goal_wrist"][sl], self.device)
                    gst = torch.from_numpy(packed["goal_states"][sl]).to(self.device)
                    g_chunks.append(
                        self.target_projector(
                            self.target_encoder(gov, gwr, gst),
                            batch_norm_no_track=(len(gst) > 4),
                        )
                    )
                epoch_goal_z = torch.cat(g_chunks, dim=0)

            acc_total = acc_fwd = acc_loc = acc_goal = acc_reg = 0.0

            for _ in range(stage1_steps):
                idx = rng.choice(pool, size=eff_batch, replace=True)
                idx1 = packed["next_idx"][idx]
                idx2 = packed["next2_idx"][idx]

                ov0 = _img_u8_to_chw_tensor(packed["overhead"][idx], self.device)
                wr0 = _img_u8_to_chw_tensor(packed["wrist"][idx], self.device)
                st0 = torch.from_numpy(packed["states"][idx]).to(self.device)

                ov1 = _img_u8_to_chw_tensor(packed["overhead"][idx1], self.device)
                wr1 = _img_u8_to_chw_tensor(packed["wrist"][idx1], self.device)
                st1 = torch.from_numpy(packed["states"][idx1]).to(self.device)

                ov2 = _img_u8_to_chw_tensor(packed["overhead"][idx2], self.device)
                wr2 = _img_u8_to_chw_tensor(packed["wrist"][idx2], self.device)
                st2 = torch.from_numpy(packed["states"][idx2]).to(self.device)

                ep_ids = torch.from_numpy(packed["ep_ids"][idx]).to(self.device)
                prev_a = torch.from_numpy(packed["prev_actions"][idx]).to(self.device)
                chunk_gt = torch.from_numpy(packed["action_chunks"][idx]).to(self.device)

                with torch.no_grad():
                    tgt_ov = torch.cat([ov1, ov2], dim=0)
                    tgt_wr = torch.cat([wr1, wr2], dim=0)
                    tgt_st = torch.cat([st1, st2], dim=0)
                    z_tgt_all = self.target_projector(
                        self.target_encoder(tgt_ov, tgt_wr, tgt_st),
                        batch_norm_no_track=True,
                    )
                    z_next_tgt, z_next2_tgt = torch.split(z_tgt_all, [eff_batch, eff_batch], dim=0)
                    z_goal_tgt = epoch_goal_z[ep_ids]

                opt_s1.zero_grad(set_to_none=True)

                ov0_aug = (ov0 + 0.015 * torch.randn_like(ov0)).clamp(0.0, 1.0)
                wr0_aug = (wr0 + 0.015 * torch.randn_like(wr0)).clamp(0.0, 1.0)
                st0_aug = st0 + 0.015 * torch.randn_like(st0)

                all_ov = torch.cat([ov0_aug, ov1], dim=0)
                all_wr = torch.cat([wr0_aug, wr1], dim=0)
                all_st = torch.cat([st0_aug, st1], dim=0)
                h_all = self.encoder(all_ov, all_wr, all_st)
                h_t, h_next = torch.split(h_all, [eff_batch, eff_batch], dim=0)
                z_t = self.projector(h_t)
                z_next = self.projector(h_next)

                z_pred1 = self.predictor(z_t, chunk_gt[:, 0, :])
                z_pred2 = self.predictor(z_pred1, chunk_gt[:, 1, :])
                fwd_loss = F.mse_loss(z_pred1, z_next_tgt) + 0.7 * F.mse_loss(z_pred2, z_next2_tgt)

                drop_mask = (torch.rand(eff_batch, 1, device=self.device) > 0.70).float()
                noisy_prev = (prev_a + 0.08 * torch.randn_like(prev_a)) * drop_mask

                z_pol = z_t.detach() if self.regularizer == "vanilla" else z_t
                local_intent = z_next - z_t
                goal_intent = z_goal_tgt.detach() - z_pol

                pred_loc = self.intact(z_pol, local_intent, noisy_prev)
                pred_goal = self.intact(z_pol, goal_intent, noisy_prev)
                loc_loss = ((pred_loc - chunk_gt).pow(2) * self._chunk_weights).mean()
                goal_arm_mse = ((pred_goal - chunk_gt).pow(2) * self._chunk_weights).mean()
                goal_grip_l1 = F.l1_loss(pred_goal[:, :, 5], chunk_gt[:, :, 5])
                goal_loss = goal_arm_mse + 0.35 * goal_grip_l1

                reg_loss = self._compute_regularizer_loss(h_t, z_t)
                dec_loss = F.mse_loss(self.decoder(z_t), ov0)
                probe_loss = F.mse_loss(self.joint_probe(z_t), st0)

                fwd_w = 1.6 if self.regularizer == "vanilla" else 0.8
                loc_w = 0.5 if self.regularizer == "vanilla" else 1.5
                goal_w = 1.0 if self.regularizer == "vanilla" else 8.0

                total = (
                    fwd_w * fwd_loss
                    + loc_w * loc_loss
                    + goal_w * goal_loss
                    + reg_loss
                    + 0.45 * dec_loss
                    + 0.45 * probe_loss
                )
                total.backward()
                torch.nn.utils.clip_grad_norm_(all_params, 2.5)
                opt_s1.step()
                self._update_ema()

                acc_total += float(total.item())
                acc_fwd += float(fwd_loss.item())
                acc_loc += float(loc_loss.item())
                acc_goal += float(goal_loss.item())
                acc_reg += float(reg_loss.item())

            rep_stats = self._calibrate_bn_and_evaluate_rank(packed, update_bn=False, max_samples=512)
            metrics = {
                "epoch": start_epoch + ep,
                "totalLoss": round(acc_total / stage1_steps, 4),
                "fwdLoss": round(acc_fwd / stage1_steps, 4),
                "localActionLoss": round(acc_loc / stage1_steps, 4),
                "goalActionLoss": round(acc_goal / stage1_steps, 4),
                "regLoss": round(acc_reg / stage1_steps, 4),
                **rep_stats,
            }
            self.metrics_history.append(metrics)
            self._weights_version += 1
            if on_epoch:
                on_epoch(metrics, ep / float(epochs))
            if ep == stage1_epochs:
                stage1_done = True

        if stage1_done and not (should_stop and should_stop()):
            frozen_stats = self._calibrate_bn_and_evaluate_rank(packed, update_bn=True, max_samples=768)
            if stage2_epochs > 0:
                last_reg = float(self.metrics_history[-1]["regLoss"]) if self.metrics_history else 0.0
                tables = self._precompute_frozen_latents(packed)
                head_params = (
                    list(self.predictor.parameters())
                    + list(self.intact.parameters())
                    + list(self.decoder.parameters())
                    + list(self.joint_probe.parameters())
                )
                s2_max_lr = 2.4e-3
                s2_min_lr = 1.5e-4
                opt_s2 = torch.optim.AdamW(head_params, lr=s2_max_lr, weight_decay=8e-4)

                self.encoder.eval()
                self.projector.eval()
                self.predictor.train()
                self.intact.train()
                self.decoder.train()
                self.joint_probe.train()

                for s2_ep in range(1, stage2_epochs + 1):
                    if should_stop and should_stop():
                        break
                    frac = (s2_ep - 1) / float(max(1, stage2_epochs - 1))
                    lr = s2_min_lr + 0.5 * (s2_max_lr - s2_min_lr) * (1.0 + math.cos(math.pi * frac))
                    for pg in opt_s2.param_groups:
                        pg["lr"] = lr

                    acc_total = acc_fwd = acc_loc = acc_goal = 0.0

                    for step_i in range(stage2_steps):
                        idx_np = rng.choice(pool, size=eff_batch, replace=True)
                        idx_t = torch.from_numpy(idx_np).to(self.device)

                        z_t = tables["z_all"][idx_t]
                        z_next = tables["z_all"][tables["next_idx"][idx_t]]
                        z_next2 = tables["z_all"][tables["next2_idx"][idx_t]]
                        z_goal = tables["z_goals"][tables["ep_ids"][idx_t]]
                        st0 = tables["states"][idx_t]
                        prev_a = tables["prev_actions"][idx_t]
                        chunk_gt = tables["action_chunks"][idx_t]

                        opt_s2.zero_grad(set_to_none=True)

                        z_noisy = z_t + 0.06 * torch.randn_like(z_t)
                        z_p1 = self.predictor(z_noisy, chunk_gt[:, 0, :])
                        z_p2 = self.predictor(z_p1, chunk_gt[:, 1, :])
                        fwd_loss = F.mse_loss(z_p1, z_next) + 0.7 * F.mse_loss(z_p2, z_next2)

                        drop_mask = (torch.rand(eff_batch, 1, device=self.device) > 0.70).float()
                        noisy_prev = (prev_a + 0.08 * torch.randn_like(prev_a)) * drop_mask

                        loc_intent = z_next - z_noisy
                        goal_intent = z_goal - z_noisy

                        pred_loc = self.intact(z_noisy, loc_intent, noisy_prev)
                        pred_goal = self.intact(z_noisy, goal_intent, noisy_prev)
                        loc_loss = ((pred_loc - chunk_gt).pow(2) * self._chunk_weights).mean()
                        goal_arm_mse = ((pred_goal - chunk_gt).pow(2) * self._chunk_weights).mean()
                        goal_grip_l1 = F.l1_loss(pred_goal[:, :, 5], chunk_gt[:, :, 5])
                        goal_loss = goal_arm_mse + 0.35 * goal_grip_l1

                        probe_loss = F.mse_loss(self.joint_probe(z_t), st0)

                        if step_i % 3 == 0:
                            ov0 = _img_u8_to_chw_tensor(packed["overhead"][idx_np], self.device)
                            dec_loss = F.mse_loss(self.decoder(z_t), ov0)
                        else:
                            dec_loss = torch.zeros((), device=self.device)

                        total = (
                            1.2 * fwd_loss
                            + 0.45 * loc_loss
                            + 7.0 * goal_loss
                            + 0.65 * dec_loss
                            + 0.5 * probe_loss
                        )
                        total.backward()
                        torch.nn.utils.clip_grad_norm_(head_params, 2.5)
                        opt_s2.step()

                        acc_total += float(total.item())
                        acc_fwd += float(fwd_loss.item())
                        acc_loc += float(loc_loss.item())
                        acc_goal += float(goal_loss.item())

                    global_ep = stage1_epochs + s2_ep
                    metrics = {
                        "epoch": start_epoch + global_ep,
                        "totalLoss": round(acc_total / stage2_steps, 4),
                        "fwdLoss": round(acc_fwd / stage2_steps, 4),
                        "localActionLoss": round(acc_loc / stage2_steps, 4),
                        "goalActionLoss": round(acc_goal / stage2_steps, 4),
                        "regLoss": last_reg,
                        **frozen_stats,
                    }
                    self.metrics_history.append(metrics)
                    self._weights_version += 1
                    if on_epoch:
                        on_epoch(metrics, global_ep / float(epochs))

        self._invalidate_goal_cache()
        self.ready = True
        self.ensembler.reset()
        self._weights_version += 1
        return list(self.metrics_history)

    @torch.no_grad()
    def _get_goal_latent(
        self, goal_over: np.ndarray, goal_wrist: np.ndarray, goal_state_rad: np.ndarray
    ) -> torch.Tensor:
        key = hash((id(goal_over), id(goal_wrist), self._weights_version))
        if self._cached_goal_z is not None and self._cached_goal_ref_id == key:
            return self._cached_goal_z
        self.target_encoder.eval()
        self.target_projector.eval()
        gov = _img_u8_to_chw_tensor(goal_over, self.device)
        gwr = _img_u8_to_chw_tensor(goal_wrist, self.device)
        gst = torch.from_numpy(normalize_joints(goal_state_rad)).to(self.device).unsqueeze(0)
        z_g = self.target_projector(self.target_encoder(gov, gwr, gst))
        self._cached_goal_ref_id = key
        self._cached_goal_z = z_g
        return z_g

    @torch.no_grad()
    def _run_cem(
        self, z_t: torch.Tensor, z_g: torch.Tensor, norm_state: np.ndarray
    ) -> Tuple[torch.Tensor, List[List[List[float]]]]:
        num_samples = 48
        num_elites = 6
        horizon = 6
        base = torch.from_numpy(norm_state).to(self.device).unsqueeze(0).repeat(horizon, 1)
        mean = base.clone()
        std = torch.full_like(mean, 0.34)
        elites = mean.unsqueeze(0).repeat(num_elites, 1, 1)

        z_tiled = z_t.repeat(num_samples, 1)
        z_g_tiled = z_g.repeat(num_samples, 1)

        for _ in range(3):
            noise = torch.randn(num_samples, horizon, JOINT_COUNT, device=self.device)
            samples = torch.clamp(mean.unsqueeze(0) + noise * std.unsqueeze(0), -1.0, 1.0)
            z_roll = z_tiled
            cost = torch.zeros(num_samples, device=self.device)
            for k in range(horizon):
                z_roll = self.predictor(z_roll, samples[:, k, :])
                w = 1.0 if k == horizon - 1 else 0.3
                cost = cost + w * (z_roll - z_g_tiled).norm(dim=-1)
            elite_idx = torch.topk(cost, k=num_elites, largest=False).indices
            elites = samples[elite_idx]
            mean = elites.mean(dim=0)
            std = elites.std(dim=0).clamp_min(0.04)

        pad_tail = mean[-1:].repeat(ACTION_CHUNK_SIZE - horizon, 1)
        full_chunk = torch.cat([mean, pad_tail], dim=0)
        elites_np = elites.cpu().numpy()
        elites_rad: List[List[List[float]]] = []
        for e in range(num_elites):
            seq = [denormalize_joints(elites_np[e, k]).tolist() for k in range(horizon)]
            elites_rad.append(seq)
        return full_chunk, elites_rad

    @torch.no_grad()
    def predict_step(
        self,
        overhead_u8: np.ndarray,
        wrist_u8: np.ndarray,
        state_rad: np.ndarray,
        goal_overhead_u8: np.ndarray,
        goal_wrist_u8: np.ndarray,
        goal_state_rad: np.ndarray,
        prev_action_rad: Optional[np.ndarray] = None,
        control_mode: ControlMode = "intact",
        include_energy_grid: bool = True,
        include_vision: bool = False,
        use_temporal_ensemble: bool = True,
    ) -> Dict[str, object]:
        t0 = time.perf_counter()
        if (
            use_temporal_ensemble
            and control_mode == "intact"
            and self.ensembler.has_pending()
            and (not include_vision or self.ensembler._cached_imagined_b64 is not None)
            and (not include_energy_grid or self.ensembler._cached_energy is not None)
        ):
            action_rad, future_joints = self.ensembler.pop_action()
            overhead_b64 = rgb_array_to_png_data_url(overhead_u8) if include_vision else None
            wrist_b64 = rgb_array_to_png_data_url(wrist_u8) if include_vision else None
            imagined_b64 = self.ensembler._cached_imagined_b64 if include_vision else None
            energy_grid = self.ensembler._cached_energy if include_energy_grid else None
            return {
                "action": action_rad,
                "actionChunk": [action_rad.tolist()],
                "predictedFutureJoints": future_joints,
                "latencyMs": round(self.ensembler._cached_latency_ms, 2),
                "latentDistance": round(self.ensembler._cached_latent_dist, 4),
                "cemCandidateSequences": None,
                "energyGrid": energy_grid,
                "overheadRgbB64": overhead_b64,
                "wristRgbB64": wrist_b64,
                "imaginedRgbB64": imagined_b64,
            }

        self.encoder.eval()
        self.projector.eval()
        self.predictor.eval()
        self.intact.eval()
        self.decoder.eval()
        self.joint_probe.eval()

        norm_state = normalize_joints(state_rad)
        norm_prev = normalize_joints(prev_action_rad if prev_action_rad is not None else state_rad)
        z_g = self._get_goal_latent(goal_overhead_u8, goal_wrist_u8, goal_state_rad)

        ov = _img_u8_to_chw_tensor(overhead_u8, self.device)
        wr = _img_u8_to_chw_tensor(wrist_u8, self.device)
        st_t = torch.from_numpy(norm_state).to(self.device).unsqueeze(0)
        prev_t = torch.from_numpy(norm_prev).to(self.device).unsqueeze(0)

        z_t = self.projector(self.encoder(ov, wr, st_t))
        latent_dist_t = (z_g - z_t).norm(dim=-1)

        cem_candidates: Optional[List[List[List[float]]]] = None
        if control_mode == "cem":
            chunk_norm, cem_candidates = self._run_cem(z_t, z_g, norm_state)
        else:
            intent = z_g - z_t
            chunk_norm = torch.clamp(self.intact(z_t, intent, prev_t).squeeze(0), -1.0, 1.0)

        future_tensors: List[torch.Tensor] = []
        z_roll = z_t
        z_next1 = z_t
        for step_idx, k in enumerate((0, 2, 5, 7)):
            a_k = chunk_norm[k : k + 1]
            z_roll = self.predictor(z_roll, a_k)
            if step_idx == 0:
                z_next1 = z_roll
            probe_j = torch.clamp(self.joint_probe(z_roll).squeeze(0), -1.0, 1.0)
            future_tensors.append(0.75 * a_k.squeeze(0) + 0.25 * probe_j)

        stacked_future = torch.stack(future_tensors, dim=0)
        combined_joints = torch.cat([chunk_norm, stacked_future], dim=0)

        energies_t: Optional[torch.Tensor] = None
        if include_energy_grid:
            n_grid = self._grid_actions.shape[0]
            z_tiled = z_t.repeat(n_grid, 1)
            z_g_tiled = z_g.repeat(n_grid, 1)
            q_tiled = st_t.repeat(n_grid, 1)
            a1 = 0.5 * q_tiled + 0.5 * self._grid_actions
            z_g1 = self.predictor(z_tiled, a1)
            z_g2 = self.predictor(z_g1, self._grid_actions)
            energies_t = (z_g2 - z_g_tiled).norm(dim=-1)

        im_t: Optional[torch.Tensor] = None
        if include_vision:
            im_t = self.decoder(z_next1).squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0)

        combined_np = combined_joints.cpu().numpy()
        latent_dist = float(latent_dist_t.item())
        chunk_np = combined_np[:ACTION_CHUNK_SIZE]
        future_np = combined_np[ACTION_CHUNK_SIZE:]

        chunk_rad = np.stack([denormalize_joints(chunk_np[k]) for k in range(ACTION_CHUNK_SIZE)], axis=0)
        future_joints = [denormalize_joints(future_np[i]).tolist() for i in range(future_np.shape[0])]

        energy_grid = None
        if energies_t is not None:
            energies = energies_t.cpu().numpy()
            energy_grid = [
                {"x": coord[0], "z": coord[1], "energy": round(float(e), 4)}
                for coord, e in zip(self._grid_coords, energies)
            ]

        imagined_b64 = None
        overhead_b64 = None
        wrist_b64 = None
        if im_t is not None:
            im_u8 = (im_t.cpu().numpy() * 255.0).round().astype(np.uint8)
            imagined_b64 = rgb_array_to_png_data_url(im_u8)
            overhead_b64 = rgb_array_to_png_data_url(overhead_u8)
            wrist_b64 = rgb_array_to_png_data_url(wrist_u8)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if use_temporal_ensemble and control_mode == "intact":
            self.ensembler.load_chunk(
                chunk_rad,
                future_joints,
                latent_dist,
                latency_ms,
                energy_grid,
                imagined_b64,
            )
            action_rad, future_joints = self.ensembler.pop_action()
        else:
            action_rad = chunk_rad[0].copy()
        return {
            "action": action_rad,
            "actionChunk": chunk_rad.tolist(),
            "predictedFutureJoints": future_joints,
            "latencyMs": latency_ms,
            "latentDistance": round(latent_dist, 4),
            "cemCandidateSequences": cem_candidates,
            "energyGrid": energy_grid,
            "overheadRgbB64": overhead_b64,
            "wristRgbB64": wrist_b64,
            "imaginedRgbB64": imagined_b64,
        }

    def save_checkpoint(self, path: str | pathlib.Path, task_kind: str) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)

        def to_fp16_state(mod: nn.Module) -> Dict[str, torch.Tensor]:
            out: Dict[str, torch.Tensor] = {}
            for k, v in mod.state_dict().items():
                t = v.detach().cpu()
                if t.is_floating_point():
                    out[k] = t.half()
                else:
                    out[k] = t
            return out

        payload = {
            "format": "intact-jepa-mps-v2",
            "task_kind": task_kind,
            "regularizer": self.regularizer,
            "latent_dim": LATENT_DIM,
            "obs_size": OBS_SIZE,
            "action_chunk_size": ACTION_CHUNK_SIZE,
            "parameter_count": self.parameter_count(),
            "metrics_history": self.metrics_history,
            "eval_success_rate": self.eval_success_rate,
            "encoder": to_fp16_state(self.encoder),
            "projector": to_fp16_state(self.projector),
            "target_encoder": to_fp16_state(self.target_encoder),
            "target_projector": to_fp16_state(self.target_projector),
            "predictor": to_fp16_state(self.predictor),
            "intact": to_fp16_state(self.intact),
            "decoder": to_fp16_state(self.decoder),
            "joint_probe": to_fp16_state(self.joint_probe),
        }
        torch.save(payload, str(p))

    def load_checkpoint(self, path: str | pathlib.Path) -> Dict[str, object]:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)

        def restore(mod: nn.Module, state: Dict[str, torch.Tensor]) -> None:
            converted: Dict[str, torch.Tensor] = {}
            for k, v in state.items():
                if v.is_floating_point():
                    converted[k] = v.float().to(self.device)
                else:
                    converted[k] = v.to(self.device)
            mod.load_state_dict(converted)

        self.regularizer = payload["regularizer"]
        restore(self.encoder, payload["encoder"])
        restore(self.projector, payload["projector"])
        restore(self.target_encoder, payload["target_encoder"])
        restore(self.target_projector, payload["target_projector"])
        restore(self.predictor, payload["predictor"])
        restore(self.intact, payload["intact"])
        restore(self.decoder, payload["decoder"])
        restore(self.joint_probe, payload["joint_probe"])

        self.metrics_history = list(payload.get("metrics_history", []))
        self.eval_success_rate = payload.get("eval_success_rate", None)
        self.ready = True
        self.ensembler.reset()
        self._invalidate_goal_cache()
        self._weights_version += 1
        return payload
