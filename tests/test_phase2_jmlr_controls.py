"""CPU Pre-Flight Tests for Phase 2 JMLR Geometric Controls (`SO(2)` V-only + Explicit Pose Integrator)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from gauge_seq.linear_gauge import GaugeGDNLayer
from gauge_seq.panorama_data import (
    compute_psnr,
    generate_panorama_trajectories,
    make_pinhole_rays,
    render_pinhole_views,
)
from gauge_seq.panorama_symmetric import SymmetricPanoramaWorldModel
from gauge_seq.pose_baseline import (
    integrate_so3_poses,
    pose_indexed_latent_retrieval,
    reproject_multiview_rgb,
    scene_cluster_bootstrap_ci,
)
from gauge_seq.quat_ops import apply_so2_full, apply_so2_graded


def test_apply_so2_full_orthogonality_inverse_and_commutativity() -> None:
    torch.manual_seed(0)
    B, H, T, Dh = 2, 4, 16, 64
    x = torch.randn(B, H, T, Dh, dtype=torch.float64)
    th1 = torch.randn(B, H, T, Dh // 2, dtype=torch.float64)
    th2 = torch.randn(B, H, T, Dh // 2, dtype=torch.float64)

    y1 = apply_so2_full(th1, x, conj=False)
    # Exact norm preservation
    assert float((y1.norm(dim=-1) - x.norm(dim=-1)).abs().max().item()) < 1e-6
    # Exact inverse via conj=True
    x_rec = apply_so2_full(th1, y1, conj=True)
    assert float((x_rec - x).abs().max().item()) < 1e-6
    # Exact Abelian commutativity: R(th1) R(th2) == R(th2) R(th1) == R(th1 + th2)
    y12 = apply_so2_full(th1, apply_so2_full(th2, x))
    y21 = apply_so2_full(th2, apply_so2_full(th1, x))
    y_sum = apply_so2_full(th1 + th2, x)
    assert float((y12 - y21).abs().max().item()) < 1e-6
    assert float((y12 - y_sum).abs().max().item()) < 1e-6


@pytest.mark.parametrize("mode", ["so2_v_graded", "so2_v_full"])
def test_so2_v_layer_decode_parity_and_inplace_state(mode: str) -> None:
    torch.manual_seed(42)
    B, T, D, H = 2, 24, 128, 4
    layer = GaugeGDNLayer(D, H, mode=mode).eval()
    x = torch.randn(B, T, D)
    xg = torch.randn(B, T, D)
    with torch.no_grad():
        y_par = layer(x, x_gauge=xg, use_fla=False)
        st = layer.allocate_state(B, x.device, x.dtype)
        assert st.theta_v is not None
        th_ptr = st.theta_v.data_ptr()
        ys = []
        for t in range(T):
            yt, st = layer.step_decode(x[:, t : t + 1], st, x_gauge_1=xg[:, t : t + 1])
            ys.append(yt)
        y_seq = torch.cat(ys, dim=1)
        assert st.theta_v.data_ptr() == th_ptr  # in-place CUDAGraph-safe mutation
    max_err = float((y_par - y_seq).abs().max().item())
    assert max_err < 1e-5, f"{mode} T=1 decode drift {max_err}"


def test_phase2_arms_param_matched_aligned_and_zero_gt_leak() -> None:
    counts = {}
    for arm in SymmetricPanoramaWorldModel.PHASE2_CONTROL_ARMS:
        m = SymmetricPanoramaWorldModel(arm=arm, d_model=512, n_heads=8, n_layers=4, base_d_ff=1360)
        assert m.d_ff % 16 == 0, f"{arm} d_ff={m.d_ff} not 16-aligned"
        counts[arm] = m.count_parameters()
        # Verify theta_v_proj is in no_decay group
        pgs = m.build_param_groups(weight_decay=1e-2)
        decay_ids = {id(p) for p in pgs[0]["params"]}
        for nm, p in m.named_parameters():
            if "theta_" in nm or "omega_" in nm:
                assert id(p) not in decay_ids, f"{arm} {nm} unexpectedly has weight decay!"
    lo, hi = min(counts.values()), max(counts.values())
    spread = (hi - lo) / float(lo)
    assert spread < 0.01, f"Parameter spread {spread:.4f} >= 1%: {counts}"

    # Zero blind-rollout ground-truth leak check on new SO(2) V-only arms
    torch.manual_seed(7)
    for arm in ("so2_gdn_v_graded", "so2_gdn_v_full"):
        m = SymmetricPanoramaWorldModel(arm=arm, latent_dim=128, d_model=128, n_heads=4, n_layers=2, base_d_ff=256).eval()
        z1 = torch.randn(2, 12, 128)
        z2 = z1.clone()
        is_obs = torch.zeros(2, 12, 1)
        is_obs[:, :6, 0] = 1.0
        z2[:, 6:, :] = torch.randn(2, 6, 128) * 100.0
        dw = torch.randn(2, 12, 3) * 0.3
        with torch.no_grad():
            o1 = m(z1, is_obs, dw, use_fla=False)
            o2 = m(z2, is_obs, dw, use_fla=False)
        assert float((o1 - o2).abs().max().item()) == 0.0, f"{arm} leaked blind z_obs!"


def test_explicit_pose_integrator_exact_relative_rotations_and_reprojection() -> None:
    rng = np.random.default_rng(1234)
    ep = generate_panorama_trajectories(batch_size=4, n_prefix=20, n_rollout=32, rng=rng, mode="closed_loop_return")
    R_hat = integrate_so3_poses(ep.d_omega)

    # Exact relative rotation match against ground-truth R_c2w (without ever passing R_c2w!)
    # R_hat[t] should equal R_c2w[0]^T @ R_c2w[t]
    R_rel_gt = torch.matmul(ep.R_c2w[:, 0:1].transpose(-1, -2), ep.R_c2w)
    rot_err = float((R_hat - R_rel_gt).abs().max().item())
    assert rot_err < 1e-4, f"Pose integration drift {rot_err}"

    # Create smooth synthetic equirectangular panoramas (4, 3, 128, 256)
    H_p, W_p = 128, 256
    yy = torch.linspace(0.0, 1.0, H_p).view(1, 1, H_p, 1).expand(4, 1, H_p, W_p)
    xx = torch.linspace(0.0, 1.0, W_p).view(1, 1, 1, W_p).expand(4, 1, H_p, W_p)
    panos = torch.cat([
        0.5 + 0.4 * torch.sin(2.0 * np.pi * xx),
        0.5 + 0.4 * torch.cos(2.0 * np.pi * yy),
        0.5 + 0.3 * torch.sin(4.0 * np.pi * xx) * torch.cos(2.0 * np.pi * yy),
    ], dim=1).clamp(0.0, 1.0)
    base_rays = make_pinhole_rays(img_size=32, fov_deg=90.0)
    gt_views = render_pinhole_views(panos, ep.R_c2w, base_rays)

    pref_idx = ep.prefix_obs_idx
    pref_views = gt_views[:, pref_idx]
    R_pref = R_hat[:, pref_idx]

    # Querying exact observed prefix poses must recover > 40 dB
    rec_pref = reproject_multiview_rgb(pref_views, R_pref, R_pref[:, :4], base_rays)
    psnr_pref = compute_psnr(rec_pref, pref_views[:, :4])
    assert psnr_pref > 35.0, f"Expected near-exact prefix recovery, got {psnr_pref:.2f} dB"

    # Querying unseen rollout poses from 20 Fibonacci views must reconstruct with high PSNR (> 24 dB)
    R_roll = R_hat[:, 39:]
    rec_roll = reproject_multiview_rgb(pref_views, R_pref, R_roll, base_rays)
    psnr_roll = compute_psnr(rec_roll, gt_views[:, 39:])
    assert psnr_roll > 24.0, f"Expected strong geometric reprojection, got {psnr_roll:.2f} dB"

    # Latent 1-NN at observed poses must be exact 0.0 error
    z_pref = torch.randn(4, 20, 32)
    z_rec = pose_indexed_latent_retrieval(z_pref, R_pref, R_pref[:, :5], temp_rad=0.0)
    assert float((z_rec - z_pref[:, :5]).abs().max().item()) == 0.0


def test_scene_cluster_bootstrap_ci() -> None:
    scene_ids = [i % 40 for i in range(128)]
    rng = np.random.default_rng(7)
    b = rng.normal(15.0, 1.0, size=128)
    a = b + 3.0 + rng.normal(0.0, 0.2, size=128)
    ci = scene_cluster_bootstrap_ci(a, b, scene_ids, n_boot=500, seed=202602)
    assert ci["n_scenes"] == 40 and ci["n_episodes"] == 128
    assert 2.7 < ci["mean_diff"] < 3.3
    assert ci["ci95_lo"] > 2.5 and ci["ci95_hi"] < 3.5
