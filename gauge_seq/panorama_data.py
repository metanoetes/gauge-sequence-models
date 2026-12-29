"""360° Equirectangular Pinhole Renderer, Trajectory Generator, Shared ResNet AE, & Image Metrics.

Matches the exact cached `polyhaven_200_256x512.npy` and `ae_64x64_512d_n200_s2500.pt` format
on Modal Volume `gauge-gdn-panoramas` for 100% apples-to-apples symmetric re-confirmation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_pinhole_rays(img_size: int = 64, fov_deg: float = 90.0, device: torch.device | str = "cpu") -> torch.Tensor:
    half_tan = math.tan(math.radians(fov_deg) * 0.5)
    lin = torch.linspace(-1.0, 1.0, img_size, device=device, dtype=torch.float32)
    yy, xx = torch.meshgrid(lin, lin, indexing="ij")
    rays = torch.stack([xx * half_tan, -yy * half_tan, torch.ones_like(xx)], dim=-1)
    return F.normalize(rays, dim=-1)


def render_pinhole_views(panos: torch.Tensor, R_c2w: torch.Tensor, base_rays: torch.Tensor) -> torch.Tensor:
    B, T, _, _ = R_c2w.shape
    S = base_rays.shape[0]
    rays_flat = base_rays.view(1, 1, S * S, 3)
    w_rays = torch.matmul(rays_flat, R_c2w.transpose(-1, -2))
    wx, wy, wz = w_rays[..., 0], w_rays[..., 1], w_rays[..., 2].clamp(-1.0, 1.0)
    u = torch.atan2(wx, wz) / math.pi
    v = -torch.asin(wy.clamp(-0.999999, 0.999999)) / (0.5 * math.pi)
    grid = torch.stack([u, v], dim=-1).view(B, T * S, S, 2)
    sampled = F.grid_sample(panos, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return sampled.view(B, 3, T, S, S).permute(0, 2, 1, 3, 4).contiguous()


def _rodrigues_torch(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    theta_sq = (wf * wf).sum(dim=-1, keepdim=True)
    small = theta_sq < 1e-6
    safe_sq = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta = torch.sqrt(safe_sq)
    A = torch.where(small, 1.0 - theta_sq / 6.0, torch.sin(theta) / theta).unsqueeze(-1)
    B = torch.where(small, 0.5 - theta_sq / 24.0, (1.0 - torch.cos(theta)) / safe_sq).unsqueeze(-1)
    wx, wy, wz = wf[..., 0], wf[..., 1], wf[..., 2]
    z = torch.zeros_like(wx)
    K = torch.stack(
        [
            torch.stack([z, -wz, wy], dim=-1),
            torch.stack([wz, z, -wx], dim=-1),
            torch.stack([-wy, wx, z], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, dtype=torch.float32, device=w.device).expand_as(K)
    return eye + A * K + B * torch.matmul(K, K)


def _rotmat_to_rotvec_np(R: np.ndarray) -> np.ndarray:
    tr = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    theta = float(np.arccos(tr))
    if theta < 1e-7:
        return np.zeros(3, dtype=np.float64)
    if abs(np.pi - theta) < 1e-5:
        vals, vecs = np.linalg.eigh(R + np.eye(3))
        axis = vecs[:, np.argmax(vals)]
        return theta * (axis / max(1e-12, float(np.linalg.norm(axis))))
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64) / (2.0 * np.sin(theta))
    return theta * axis


def _rodrigues_np(w: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(w))
    if theta < 1e-8:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _random_so3_np(rng: np.random.Generator) -> np.ndarray:
    q = rng.normal(size=4)
    q /= max(1e-12, float(np.linalg.norm(q)))
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _fibonacci_sphere_orientations(n_prefix: int, rng: np.random.Generator) -> List[np.ndarray]:
    Q_base = _random_so3_np(rng)
    n_eq = max(4, round(n_prefix * 0.4))
    n_up = max(2, (n_prefix - n_eq) // 2)
    n_dn = max(2, n_prefix - n_eq - n_up)
    specs: List[Tuple[float, float]] = []
    for i in range(n_eq):
        specs.append((2.0 * math.pi * i / n_eq, 0.0))
    for i in range(n_up):
        specs.append((2.0 * math.pi * i / n_up + 0.3, math.radians(48.0)))
    for i in range(n_dn):
        specs.append((2.0 * math.pi * i / n_dn + 0.6, math.radians(-48.0)))
    specs = specs[:n_prefix]

    orientations: List[np.ndarray] = []
    for yaw, pitch in specs:
        yaw_j = yaw + float(rng.uniform(-0.12, 0.12))
        pitch_j = pitch + float(rng.uniform(-0.10, 0.10))
        cp, sp = math.cos(pitch_j), math.sin(pitch_j)
        cy, sy = math.cos(yaw_j), math.sin(yaw_j)
        fwd = np.array([cp * sy, sp, cp * cy], dtype=np.float64)
        fwd /= max(1e-12, float(np.linalg.norm(fwd)))
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(up_ref, fwd)
        right /= max(1e-12, float(np.linalg.norm(right)))
        up = np.cross(fwd, right)
        roll = float(rng.uniform(-0.25, 0.25))
        c, s = math.cos(roll), math.sin(roll)
        r_mat = np.stack([c * right + s * up, -s * right + c * up, fwd], axis=-1)
        orientations.append(Q_base @ r_mat)
    shift = int(rng.integers(0, n_prefix))
    return orientations[shift:] + orientations[:shift]


@dataclass
class PanoramaEpisodeBatch:
    R_c2w: torch.Tensor
    d_omega: torch.Tensor
    is_obs: torch.Tensor
    eval_mask: torch.Tensor
    prefix_obs_idx: torch.Tensor


def generate_panorama_trajectories(
    batch_size: int,
    n_prefix: int,
    n_rollout: int,
    rng: np.random.Generator,
    mode: str = "random",
    max_step_rad: float = 0.78,
    device: torch.device | str = "cpu",
) -> PanoramaEpisodeBatch:
    T_seq = (2 * n_prefix - 1) + n_rollout
    R_all = np.zeros((batch_size, T_seq, 3, 3), dtype=np.float32)
    dw_all = np.zeros((batch_size, T_seq, 3), dtype=np.float32)
    is_obs = np.zeros((batch_size, T_seq, 1), dtype=np.float32)
    eval_mask = np.zeros((batch_size, T_seq), dtype=bool)
    prefix_obs_idx = np.array([2 * i for i in range(n_prefix)], dtype=np.int64)

    for b in range(batch_size):
        pref_Rs = _fibonacci_sphere_orientations(n_prefix, rng)
        R_all[b, 0] = pref_Rs[0].astype(np.float32)
        is_obs[b, 0, 0] = 1.0
        for i in range(1, n_prefix):
            dR = pref_Rs[i - 1].T @ pref_Rs[i]
            w = _rotmat_to_rotvec_np(dR)
            pos_act = 2 * i - 1
            pos_obs = 2 * i
            R_all[b, pos_act] = pref_Rs[i].astype(np.float32)
            dw_all[b, pos_act] = w.astype(np.float32)
            R_all[b, pos_obs] = pref_Rs[i].astype(np.float32)
            is_obs[b, pos_obs, 0] = 1.0

        roll_start = 2 * n_prefix - 1
        R_cur = pref_Rs[-1].copy()
        if mode == "random":
            for k in range(n_rollout):
                ax = rng.normal(size=3)
                ax /= max(1e-12, float(np.linalg.norm(ax)))
                w = ax * float(rng.uniform(0.15, max_step_rad))
                R_cur = R_cur @ _rodrigues_np(w)
                R_all[b, roll_start + k] = R_cur.astype(np.float32)
                dw_all[b, roll_start + k] = w.astype(np.float32)
            eval_mask[b, roll_start:] = True
        elif mode == "commutator_loop":
            roll_dws: List[np.ndarray] = []
            while len(roll_dws) + 4 <= n_rollout:
                a = rng.normal(size=3)
                a /= max(1e-12, float(np.linalg.norm(a)))
                bv = rng.normal(size=3)
                bv -= np.dot(bv, a) * a
                bv /= max(1e-12, float(np.linalg.norm(bv)))
                ang = float(rng.uniform(0.50, max_step_rad))
                roll_dws.extend([ang * a, ang * bv, -ang * a, -ang * bv])
            while len(roll_dws) < n_rollout:
                roll_dws.append(np.zeros(3, dtype=np.float64))
            for k, w in enumerate(roll_dws):
                R_cur = R_cur @ _rodrigues_np(w)
                R_all[b, roll_start + k] = R_cur.astype(np.float32)
                dw_all[b, roll_start + k] = w.astype(np.float32)
            eval_mask[b, roll_start:] = True
        elif mode == "closed_loop_return":
            assert n_rollout >= 16
            t_star = int(rng.integers(0, n_prefix))
            R_target = pref_Rs[t_star]
            n_excursion = n_rollout - 12
            roll_pairs = []
            for _ in range(n_excursion):
                ax = rng.normal(size=3)
                ax /= max(1e-12, float(np.linalg.norm(ax)))
                w = ax * float(rng.uniform(0.25, max_step_rad))
                R_cur = R_cur @ _rodrigues_np(w)
                roll_pairs.append((R_cur.copy(), w))
            w_ret = _rotmat_to_rotvec_np(R_cur.T @ R_target)
            for _ in range(4):
                w = w_ret / 4.0
                R_cur = R_cur @ _rodrigues_np(w)
                roll_pairs.append((R_cur.copy(), w))
            for _ in range(8):
                ax = rng.normal(size=3)
                ax /= max(1e-12, float(np.linalg.norm(ax)))
                w = ax * float(rng.uniform(0.05, 0.25))
                R_cur = R_cur @ _rodrigues_np(w)
                roll_pairs.append((R_cur.copy(), w))
            for k, (Rk, wk) in enumerate(roll_pairs):
                R_all[b, roll_start + k] = Rk.astype(np.float32)
                dw_all[b, roll_start + k] = wk.astype(np.float32)
            eval_mask[b, T_seq - 9 :] = True
        else:
            raise ValueError(f"Unknown mode {mode!r}")

    return PanoramaEpisodeBatch(
        R_c2w=torch.from_numpy(R_all).to(device=device),
        d_omega=torch.from_numpy(dw_all).to(device=device),
        is_obs=torch.from_numpy(is_obs).to(device=device),
        eval_mask=torch.from_numpy(eval_mask).to(device=device),
        prefix_obs_idx=torch.from_numpy(prefix_obs_idx).to(device=device),
    )


def _rotmat_to_rotvec_torch(R: torch.Tensor) -> torch.Tensor:
    Rf = R.float()
    tr = (Rf[..., 0, 0] + Rf[..., 1, 1] + Rf[..., 2, 2] - 1.0) * 0.5
    tr = tr.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(tr)
    vee = torch.stack(
        [Rf[..., 2, 1] - Rf[..., 1, 2], Rf[..., 0, 2] - Rf[..., 2, 0], Rf[..., 1, 0] - Rf[..., 0, 1]], dim=-1
    )
    small = theta < 1e-4
    safe_sin = torch.where(small, torch.ones_like(theta), torch.sin(theta))
    coeff = torch.where(small, 0.5 + (theta * theta) / 12.0, theta / (2.0 * safe_sin))
    return coeff.unsqueeze(-1) * vee


def _quat_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    q = F.normalize(q.float(), dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], dim=-1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], dim=-1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


@torch.no_grad()
def generate_panorama_train_batch_gpu(
    batch_size: int,
    n_prefix: int,
    n_rollout: int,
    device: torch.device | str,
    mode: str = "random",
    max_step_rad: float = 0.78,
) -> PanoramaEpisodeBatch:
    T_seq = (2 * n_prefix - 1) + n_rollout
    n_eq = max(4, round(n_prefix * 0.4))
    n_up = max(2, (n_prefix - n_eq) // 2)
    n_dn = max(2, n_prefix - n_eq - n_up)
    yaws_list = (
        [2.0 * math.pi * i / n_eq for i in range(n_eq)]
        + [2.0 * math.pi * i / n_up + 0.3 for i in range(n_up)]
        + [2.0 * math.pi * i / n_dn + 0.6 for i in range(n_dn)]
    )[:n_prefix]
    pitches_list = ([0.0] * n_eq + [math.radians(48.0)] * n_up + [math.radians(-48.0)] * n_dn)[:n_prefix]

    yaws = torch.tensor(yaws_list, device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1)
    pitches = torch.tensor(pitches_list, device=device, dtype=torch.float32).unsqueeze(0).expand(batch_size, -1)
    yaws = yaws + (torch.rand(batch_size, n_prefix, device=device) * 0.24 - 0.12)
    pitches = pitches + (torch.rand(batch_size, n_prefix, device=device) * 0.20 - 0.10)
    rolls = torch.rand(batch_size, n_prefix, device=device) * 0.50 - 0.25

    cp, sp = torch.cos(pitches), torch.sin(pitches)
    cy, sy = torch.cos(yaws), torch.sin(yaws)
    fwd = F.normalize(torch.stack([cp * sy, sp, cp * cy], dim=-1), dim=-1)
    up_ref = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32).view(1, 1, 3).expand_as(fwd)
    right = F.normalize(torch.linalg.cross(up_ref, fwd, dim=-1), dim=-1)
    up = torch.linalg.cross(fwd, right, dim=-1)
    cr, sr = torch.cos(rolls).unsqueeze(-1), torch.sin(rolls).unsqueeze(-1)
    R_local = torch.stack([cr * right + sr * up, -sr * right + cr * up, fwd], dim=-1)

    Q_base = _quat_to_rotmat_torch(torch.randn(batch_size, 4, device=device)).unsqueeze(1)
    R_pref = torch.matmul(Q_base, R_local)
    shifts = torch.randint(0, n_prefix, (batch_size, 1), device=device)
    idx_shift = (torch.arange(n_prefix, device=device).unsqueeze(0) + shifts) % n_prefix
    R_pref = torch.gather(R_pref, 1, idx_shift.unsqueeze(-1).unsqueeze(-1).expand(batch_size, n_prefix, 3, 3))

    dR_pref = torch.matmul(R_pref[:, :-1].transpose(-1, -2), R_pref[:, 1:])
    dw_pref = _rotmat_to_rotvec_torch(dR_pref)

    R_all = torch.zeros((batch_size, T_seq, 3, 3), device=device, dtype=torch.float32)
    dw_all = torch.zeros((batch_size, T_seq, 3), device=device, dtype=torch.float32)
    is_obs = torch.zeros((batch_size, T_seq, 1), device=device, dtype=torch.float32)
    eval_mask = torch.zeros((batch_size, T_seq), device=device, dtype=torch.bool)
    prefix_obs_idx = torch.arange(0, 2 * n_prefix, 2, device=device, dtype=torch.long)

    R_all[:, 0] = R_pref[:, 0]
    is_obs[:, 0, 0] = 1.0
    pos_act = torch.arange(1, 2 * n_prefix - 1, 2, device=device)
    pos_obs = torch.arange(2, 2 * n_prefix, 2, device=device)
    R_all[:, pos_act] = R_pref[:, 1:]
    dw_all[:, pos_act] = dw_pref
    R_all[:, pos_obs] = R_pref[:, 1:]
    is_obs[:, pos_obs, 0] = 1.0

    roll_start = 2 * n_prefix - 1
    R_cur = R_pref[:, -1]

    if mode == "random":
        ax = F.normalize(torch.randn(batch_size, n_rollout, 3, device=device), dim=-1)
        ang = 0.15 + (max_step_rad - 0.15) * torch.rand(batch_size, n_rollout, 1, device=device)
        dw_roll = ax * ang
        dR_roll = _rodrigues_torch(dw_roll)
        R_rolls = []
        for k in range(n_rollout):
            R_cur = torch.matmul(R_cur, dR_roll[:, k])
            R_rolls.append(R_cur)
        R_all[:, roll_start:] = torch.stack(R_rolls, dim=1)
        dw_all[:, roll_start:] = dw_roll
        eval_mask[:, roll_start:] = True
    elif mode == "closed_loop_return":
        assert n_rollout >= 16
        t_star = torch.randint(0, n_prefix, (batch_size,), device=device)
        R_target = R_pref[torch.arange(batch_size, device=device), t_star]
        n_exc = n_rollout - 12
        ax_e = F.normalize(torch.randn(batch_size, n_exc, 3, device=device), dim=-1)
        dw_e = ax_e * (0.25 + (max_step_rad - 0.25) * torch.rand(batch_size, n_exc, 1, device=device))
        dR_e = _rodrigues_torch(dw_e)
        R_rolls, dw_rolls = [], []
        for k in range(n_exc):
            R_cur = torch.matmul(R_cur, dR_e[:, k])
            R_rolls.append(R_cur)
            dw_rolls.append(dw_e[:, k])
        w_ret = _rotmat_to_rotvec_torch(torch.matmul(R_cur.transpose(-1, -2), R_target)) / 4.0
        dR_ret = _rodrigues_torch(w_ret)
        for _ in range(4):
            R_cur = torch.matmul(R_cur, dR_ret)
            R_rolls.append(R_cur)
            dw_rolls.append(w_ret)
        ax_s = F.normalize(torch.randn(batch_size, 8, 3, device=device), dim=-1)
        dw_s = ax_s * (0.05 + 0.20 * torch.rand(batch_size, 8, 1, device=device))
        dR_s = _rodrigues_torch(dw_s)
        for k in range(8):
            R_cur = torch.matmul(R_cur, dR_s[:, k])
            R_rolls.append(R_cur)
            dw_rolls.append(dw_s[:, k])
        R_all[:, roll_start:] = torch.stack(R_rolls, dim=1)
        dw_all[:, roll_start:] = torch.stack(dw_rolls, dim=1)
        eval_mask[:, T_seq - 9 :] = True
    else:
        raise ValueError(f"Unsupported GPU train mode {mode!r}")

    return PanoramaEpisodeBatch(
        R_c2w=R_all,
        d_omega=dw_all,
        is_obs=is_obs,
        eval_mask=eval_mask,
        prefix_obs_idx=prefix_obs_idx,
    )


class _ResBlock(nn.Module):
    def __init__(self, ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(8, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class PanoramaAutoencoder(nn.Module):
    """Exact checkpoint-compatible 64x64 <-> 512D (4x4x32) ResNet Autoencoder."""

    def __init__(self, latent_dim: int = 512) -> None:
        super().__init__()
        assert latent_dim == 512
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),
            _ResBlock(64),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            _ResBlock(128),
            nn.Conv2d(128, 192, 4, stride=2, padding=1),
            _ResBlock(192),
            nn.Conv2d(192, 256, 4, stride=2, padding=1),
            _ResBlock(256),
            nn.GroupNorm(8, 256),
            nn.SiLU(),
            nn.Conv2d(256, 32, 1),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 256, 1),
            _ResBlock(256),
            nn.ConvTranspose2d(256, 192, 4, stride=2, padding=1),
            _ResBlock(192),
            nn.ConvTranspose2d(192, 128, 4, stride=2, padding=1),
            _ResBlock(128),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            _ResBlock(64),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, img: torch.Tensor) -> torch.Tensor:
        lead = img.shape[:-3]
        x = img.reshape(-1, 3, 64, 64)
        return self.encoder(x).flatten(1).view(*lead, 512)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        lead = z.shape[:-1]
        x = z.reshape(-1, 32, 4, 4)
        return self.decoder(x).view(*lead, 3, 64, 64)

    def forward(self, img: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(img)
        return self.decode(z), z


def compute_psnr(pred: torch.Tensor, target: torch.Tensor) -> float:
    mse = (pred.float() - target.float()).pow(2).flatten(1).mean(dim=1).clamp(min=1e-10)
    return float((-10.0 * torch.log10(mse)).mean().item())


def compute_ssim_simple(pred: torch.Tensor, target: torch.Tensor) -> float:
    p = pred.float().reshape(-1, 3, pred.shape[-2], pred.shape[-1])
    t = target.float().reshape(-1, 3, target.shape[-2], target.shape[-1])
    mu_p = F.avg_pool2d(p, 7, stride=1, padding=3)
    mu_t = F.avg_pool2d(t, 7, stride=1, padding=3)
    sig_p = F.avg_pool2d(p * p, 7, stride=1, padding=3) - mu_p * mu_p
    sig_t = F.avg_pool2d(t * t, 7, stride=1, padding=3) - mu_t * mu_t
    sig_pt = F.avg_pool2d(p * t, 7, stride=1, padding=3) - mu_p * mu_t
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_p * mu_t + c1) * (2 * sig_pt + c2)) / ((mu_p**2 + mu_t**2 + c1) * (sig_p + sig_t + c2) + 1e-8)
    return float(ssim.mean().item())
