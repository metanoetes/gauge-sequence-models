"""Explicit SO(3) Pose-Integrating Scene-Reconstruction Baselines & 40-Scene Cluster Bootstrap.

Zero-learning geometric reference baselines operating strictly on the exact causal inputs
provided to neural panorama world models:
  - 20 observed prefix frames (`is_obs == 1`), and
  - Causal relative angular velocity increments `d_omega` (starting from `R_hat[0] = I_3`,
    ZERO access to ground-truth global camera orientation `R_c2w[0]` or ground-truth panoramas!).

Provides:
  1. `integrate_so3_poses(d_omega)`: Causal `R_hat[t] = R_hat[t-1] @ exp([d_omega[t]]_x)`.
  2. `reproject_multiview_rgb(...)`: Multi-view pinhole ray reprojection + smooth view-angle
     blending from the observed RGB prefix images (geometric-engineering ceiling).
  3. `pose_indexed_latent_retrieval(...)`: Geodesic nearest-pose (`1-NN`) and soft geodesic-weighted
     (`k-NN`) retrieval over the observed prefix AE latents (inside the identical 512-d AE bottleneck).
  4. `scene_cluster_bootstrap_ci(...)`: Paired bootstrap 95% CI clustered by unique unseen scene.
"""

from __future__ import annotations

import math
from typing import Dict, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from .panorama_data import _rodrigues_torch


def integrate_so3_poses(d_omega: torch.Tensor) -> torch.Tensor:
    """Causally integrate relative SO(3) rotations from `d_omega: (B, T, 3)` starting at `R_0 = I_3`.

    Matches the exact trajectory convention in `panorama_data.py`:
      - Step 0: `R_hat[:, 0] = I_3` (camera-0 frame)
      - Step t >= 1: `R_hat[:, t] = R_hat[:, t-1] @ exp([d_omega[:, t]]_x)`
    Relative rotations `R_hat[:, s]^T @ R_hat[:, t]` equal ground-truth `R_c2w[:, s]^T @ R_c2w[:, t]`
    without ever observing `R_c2w`.
    """
    B, T, _ = d_omega.shape
    device = d_omega.device
    dR = _rodrigues_torch(d_omega.float())  # (B, T, 3, 3)
    R_list = [torch.eye(3, device=device, dtype=torch.float32).unsqueeze(0).expand(B, 3, 3)]
    R_cur = R_list[0]
    for t in range(1, T):
        R_cur = torch.matmul(R_cur, dR[:, t])
        R_list.append(R_cur)
    return torch.stack(R_list, dim=1)  # (B, T, 3, 3)


@torch.no_grad()
def reproject_multiview_rgb(
    prefix_views: torch.Tensor,
    R_prefix: torch.Tensor,
    R_query: torch.Tensor,
    base_rays: torch.Tensor,
    fov_deg: float = 90.0,
) -> torch.Tensor:
    """Reconstruct query pinhole views directly by multi-view spherical ray reprojection.

    Args:
        prefix_views: `(B, N_p, 3, S, S)` observed RGB images in `[0, 1]`.
        R_prefix: `(B, N_p, 3, 3)` causally integrated prefix camera orientations (in camera-0 frame).
        R_query: `(B, N_q, 3, 3)` causally integrated query camera orientations (in camera-0 frame).
        base_rays: `(S, S, 3)` unit camera-frame pinhole rays from `make_pinhole_rays`.
        fov_deg: horizontal/vertical field of view in degrees (default `90.0`).

    Returns:
        `(B, N_q, 3, S, S)` reconstructed RGB views in `[0, 1]`.
    """
    B, N_p, C, S, _ = prefix_views.shape
    N_q = R_query.shape[1]
    device = prefix_views.device
    half_tan = math.tan(math.radians(fov_deg) * 0.5)

    # Relative rotations from query camera to each prefix camera: R_rel[b, q, p] = R_p^T @ R_q
    # World ray of query pixel is R_q @ r_base; in prefix camera frame it is R_p^T @ R_q @ r_base.
    R_rel = torch.matmul(
        R_prefix.float().unsqueeze(1).transpose(-1, -2),  # (B, 1, N_p, 3, 3)
        R_query.float().unsqueeze(2),                     # (B, N_q, 1, 3, 3)
    )  # (B, N_q, N_p, 3, 3)

    rays_flat = base_rays.float().view(1, 1, 1, S * S, 3)
    mean_rgb = prefix_views.float().mean(dim=(1, 3, 4), keepdim=False).view(B, 1, C, 1, 1)

    out_chunks = []
    # Process queries in small chunks to stay lean on GPU/CPU memory
    q_chunk = 16
    pv_flat = prefix_views.float().reshape(B * N_p, C, S, S)
    for qs in range(0, N_q, q_chunk):
        qe = min(N_q, qs + q_chunk)
        nq = qe - qs
        R_c = R_rel[:, qs:qe]  # (B, nq, N_p, 3, 3)
        # Transform rays into each prefix camera frame: (B, nq, N_p, S*S, 3)
        r_src = torch.matmul(rays_flat, R_c.transpose(-1, -2))
        sx = r_src[..., 0]
        sy = r_src[..., 1]
        sz = r_src[..., 2]

        # Pinhole projection matching make_pinhole_rays: x = u * half_tan * z, y = -v * half_tan * z
        z_safe = sz.clamp(min=1e-4)
        u = sx / (z_safe * half_tan)
        v = -sy / (z_safe * half_tan)
        in_fov = (sz > 1e-3) & (u.abs() <= 1.0) & (v.abs() <= 1.0)

        # Smooth center-proximity + viewing-angle weight (prefers rays near center of a prefix view)
        edge_margin = (1.0 - torch.maximum(u.abs(), v.abs())).clamp(min=0.0)
        w = torch.where(in_fov, (sz.clamp(min=0.0) ** 4) * (edge_margin + 0.05) ** 2, torch.zeros_like(sz))

        # Sample prefix_views via grid_sample: reshape to (B * N_p, nq * S, S, 2)
        grid = torch.stack([u, v], dim=-1).permute(0, 2, 1, 3, 4).reshape(B * N_p, nq * S, S, 2)
        sampled = F.grid_sample(pv_flat, grid, mode="bilinear", padding_mode="border", align_corners=True)
        # (B * N_p, C, nq * S, S) -> (B, nq, N_p, C, S, S)
        sampled = sampled.view(B, N_p, C, nq, S, S).permute(0, 3, 1, 2, 4, 5)
        w_5d = w.view(B, nq, N_p, 1, S, S)

        num = (sampled * w_5d).sum(dim=2)  # (B, nq, C, S, S)
        den = w_5d.sum(dim=2)             # (B, nq, 1, S, S)
        has_cov = den > 1e-8
        rec = torch.where(has_cov, num / den.clamp(min=1e-8), mean_rgb.expand(B, nq, C, S, S))
        out_chunks.append(rec.clamp(0.0, 1.0))

    return torch.cat(out_chunks, dim=1)


@torch.no_grad()
def pose_indexed_latent_retrieval(
    prefix_latents: torch.Tensor,
    R_prefix: torch.Tensor,
    R_query: torch.Tensor,
    temp_rad: float = 0.25,
) -> torch.Tensor:
    """Retrieve query AE latents using exact causally integrated SO(3) geodesic distances.

    Args:
        prefix_latents: `(B, N_p, D)` observed prefix AE latents.
        R_prefix: `(B, N_p, 3, 3)` integrated prefix poses.
        R_query: `(B, N_q, 3, 3)` integrated query poses.
        temp_rad: geodesic softmax temperature in radians (`<= 0.0` performs strict 1-NN lookup).

    Returns:
        `(B, N_q, D)` retrieved latents.
    """
    R_rel = torch.matmul(
        R_prefix.float().unsqueeze(1).transpose(-1, -2),  # (B, 1, N_p, 3, 3)
        R_query.float().unsqueeze(2),                     # (B, N_q, 1, 3, 3)
    )  # (B, N_q, N_p, 3, 3)
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_th = ((tr - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    theta = torch.acos(cos_th)  # (B, N_q, N_p) geodesic angle in [0, pi]

    if temp_rad <= 0.0:
        idx = theta.argmin(dim=-1)  # (B, N_q)
        idx_exp = idx.unsqueeze(-1).expand(-1, -1, prefix_latents.shape[-1])
        return torch.gather(prefix_latents, dim=1, index=idx_exp)

    weights = F.softmax(-theta / float(temp_rad), dim=-1)  # (B, N_q, N_p)
    return torch.matmul(weights, prefix_latents.float()).to(prefix_latents.dtype)


def scene_cluster_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    scene_ids: Sequence[int],
    n_boot: int = 2000,
    seed: int = 202602,
) -> Dict[str, float]:
    """Compute paired bootstrap 95% CI clustered by unique unseen scene ID (zero pseudoreplication)."""
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    sids = np.asarray(scene_ids, dtype=np.int64)
    if not (a.shape == b.shape == sids.shape and a.ndim == 1 and len(a) > 0):
        raise ValueError(f"Expected matching non-empty 1D arrays, got {a.shape}, {b.shape}, {sids.shape}")

    uniq_scenes = np.unique(sids)
    scene_diffs = np.array([float((a[sids == s] - b[sids == s]).mean()) for s in uniq_scenes], dtype=np.float64)
    n_scenes = len(scene_diffs)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_scenes, size=(n_boot, n_scenes))
    boot_means = scene_diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    se = float(scene_diffs.std(ddof=1) / math.sqrt(n_scenes)) if n_scenes > 1 else 0.0
    return {
        "n_scenes": int(n_scenes),
        "n_episodes": int(len(a)),
        "mean_diff": round(float(scene_diffs.mean()), 4),
        "se": round(se, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }
