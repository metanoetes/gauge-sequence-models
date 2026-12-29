"""Unit tests for unified `gauge_seq.quat_ops` and `gauge_seq.triton_quat` math core."""

from __future__ import annotations

import math
import torch
from torch.autograd import gradcheck

from gauge_seq.quat_ops import (
    apply_ko_omega,
    effective_rank_3d,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_cayley2x2,
    quat_conj,
    quat_exp,
    quat_mul,
    quat_to_rotmat,
    smooth_norm_clamp,
)
from gauge_seq.triton_quat import fast_quat_act_so3, fast_quat_act_so3_pair, fast_quat_exp_scan


def test_quat_exp_exact_half_angle_convention():
    """Adjoint SO(3) rotation angle of `quat_exp(w, half_angle=True)` must equal `||w||` exactly."""
    for angle in (0.0, 1e-5, 0.37, math.pi / 2.0, 2.5, math.pi):
        axis = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64)
        axis = axis / axis.norm()
        w = axis * angle
        q = quat_exp(w, half_angle=True)
        R = quat_to_rotmat(q)
        cos_a = max(-1.0, min(1.0, 0.5 * (R.trace().item() - 1.0)))
        measured = math.acos(cos_a)
        assert abs(measured - angle) < 1e-12, f"Expected {angle}, got {measured}"


def test_smooth_norm_clamp_bounds_so3_angle_below_pi():
    """With half_angle=True, smooth_norm_clamp(max_norm=2.5) keeps single-step SO(3) angle < 2.5 < pi."""
    torch.manual_seed(0)
    w = torch.randn(100, 3, dtype=torch.float64) * 50.0
    wc = smooth_norm_clamp(w, max_norm=2.5)
    assert wc.norm(dim=-1).max().item() <= 2.5 + 1e-12
    R = quat_to_rotmat(quat_exp(wc, half_angle=True))
    angles = torch.acos(((R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2] - 1.0) * 0.5).clamp(-1.0, 1.0))
    assert angles.max().item() <= 2.5 + 1e-12 < math.pi


def test_cayley2_and_cayley2x2_exact_180deg_norms_and_slopes():
    """Verify finite 180-deg norms: `quat_cayley2` at ||w||=2 (slope 0.5) & `quat_cayley2x2` at 0.8284 (slope 0.854)."""
    # quat_cayley2 at ||w|| = 2 -> w_0 = 0 (180 deg)
    w2 = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)
    q2 = quat_cayley2(w2)
    assert abs(q2[0].item()) < 1e-15
    R2 = quat_to_rotmat(q2)
    assert abs(R2.trace().item() - (-1.0)) < 1e-14

    # Finite-difference angle slope of quat_cayley2 at r=2 vs r=0 -> exactly 0.500
    eps = 1e-6
    def _angle(q):
        return 2.0 * math.atan2(q[1:].norm().item(), q[0].item())
    slope_origin = (_angle(quat_cayley2(torch.tensor([eps, 0.0, 0.0], dtype=torch.float64))) - 0.0) / eps
    slope_r2 = (
        _angle(quat_cayley2(torch.tensor([2.0 + eps, 0.0, 0.0], dtype=torch.float64)))
        - _angle(quat_cayley2(torch.tensor([2.0 - eps, 0.0, 0.0], dtype=torch.float64)))
    ) / (2.0 * eps)
    assert abs(slope_r2 / slope_origin - 0.5) < 1e-6

    # quat_cayley2x2 at r = 2*(sqrt(2)-1) ~= 0.8284 -> 180 deg with relative slope (1 / (1 + r^2/4)) = 1 / (2 - sqrt(2))? Wait: 1/(1+(sqrt(2)-1)^2) = 0.853553
    r = 2.0 * (math.sqrt(2.0) - 1.0)
    wr = torch.tensor([r, 0.0, 0.0], dtype=torch.float64)
    q2x2 = quat_cayley2x2(wr, wr)
    assert abs(q2x2[0].item()) < 1e-15
    slope_2x2 = (
        _angle(quat_cayley2x2(torch.tensor([r + eps, 0.0, 0.0], dtype=torch.float64), torch.tensor([r + eps, 0.0, 0.0], dtype=torch.float64)))
        - _angle(quat_cayley2x2(torch.tensor([r - eps, 0.0, 0.0], dtype=torch.float64), torch.tensor([r - eps, 0.0, 0.0], dtype=torch.float64)))
    ) / (2.0 * eps)
    slope_2x2_origin = _angle(quat_cayley2x2(torch.tensor([eps, 0.0, 0.0], dtype=torch.float64), torch.tensor([eps, 0.0, 0.0], dtype=torch.float64))) / eps
    expected_ratio = 1.0 / (1.0 + 0.25 * r * r)  # ~= 0.853553
    assert abs(slope_2x2 / slope_2x2_origin - expected_ratio) < 1e-5


def test_parallel_scan_and_fused_exp_scan_exact_gradcheck_fp64():
    """Verify O(log T) forward matches sequential product AND O(T) Lie VJP passes exact fp64 gradcheck."""
    torch.manual_seed(42)
    B, H, T, B4 = 1, 2, 7, 2
    omega = (torch.randn(B, H, T, B4, 3, dtype=torch.float64) * 0.4).requires_grad_(True)

    # Forward match vs sequential
    g_fast = fast_quat_exp_scan(omega, half_angle=True)
    u = quat_exp(omega, half_angle=True)
    g_seq = [u[:, :, 0]]
    for t in range(1, T):
        g_seq.append(quat_mul(u[:, :, t], g_seq[-1]))
    g_seq_t = torch.stack(g_seq, dim=2)
    assert (g_fast - g_seq_t).abs().max().item() < 1e-14

    # Exact VJP gradcheck on both scan and Rodrigues action
    assert gradcheck(lambda w: fast_quat_exp_scan(w, True), (omega,), eps=1e-6, atol=1e-5)
    assert gradcheck(lambda w: parallel_quat_scan(quat_cayley2(w)), (omega,), eps=1e-6, atol=1e-5)

    g_in = g_fast.detach().requires_grad_(True)
    x_in = torch.randn(B, H, T, B4 * 4, dtype=torch.float64, requires_grad=True)
    assert gradcheck(lambda g, x: fast_quat_act_so3(g, x, False), (g_in, x_in), eps=1e-6, atol=1e-5)
    assert gradcheck(lambda g, x: fast_quat_act_so3(g, x, True), (g_in, x_in), eps=1e-6, atol=1e-5)


def test_ko_abelianize_preserves_norm_and_collapses_rank_to_1():
    torch.manual_seed(7)
    w = torch.randn(2, 4, 32, 2, 3)
    assert effective_rank_3d(w).item() > 2.5
    u1 = torch.tensor([0.0, 1.0, 0.0])
    w_ab = apply_ko_omega(w, "abelianize_rank1", u1)
    assert (w_ab.norm(dim=-1) - w.norm(dim=-1)).abs().max().item() < 1e-6
    assert effective_rank_3d(w_ab).item() < 1.01
    assert apply_ko_omega(w, "zero_gauge").abs().max().item() == 0.0
