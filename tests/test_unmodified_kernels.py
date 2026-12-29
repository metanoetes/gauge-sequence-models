"""Unit tests for Proposition 1 (Unmodified FLA Reduction), Softmax Gauge-RoPE, and T=1 Decode Parity."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from gauge_seq import (
    GaugeGDNLayer,
    GaugeRoPELayer,
    gated_deltanet_recurrence,
    parallel_quat_scan,
    quat_act_so3,
    quat_exp,
)
from gauge_seq.softmax_gauge import StandardRoPELayer
from gauge_seq.triton_quat import fast_quat_act_so3_pair


def test_proposition1_exact_two_sided_gdn_reduction_fp64():
    """Lab-frame M_t^- = alpha_t T_{U_v} M_{t-1} T_{U_k}^T must match unmodified GDN to < 1e-13 in fp64."""
    torch.manual_seed(123)
    B, H, T, Dh = 2, 2, 24, 16
    B4 = Dh // 4
    q = torch.randn(B, H, T, Dh, dtype=torch.float64)
    k = F.normalize(torch.randn(B, H, T, Dh, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T, Dh, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64) + 1.5)
    beta = 1.6 * torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64))

    u_k = quat_exp(torch.randn(B, H, T, B4, 3, dtype=torch.float64) * 0.7)
    u_v = quat_exp(torch.randn(B, H, T, B4, 3, dtype=torch.float64) * 0.7)
    g_k = parallel_quat_scan(u_k)
    g_v = parallel_quat_scan(u_v)

    # Explicit lab-frame recurrence
    M = torch.zeros(B, H, Dh, Dh, dtype=torch.float64)
    y_lab = []
    for t in range(T):
        # Row conjugation by U_v, col conjugation by U_k
        M_v = quat_act_so3(u_v[:, :, t].unsqueeze(2), M.transpose(-1, -2).contiguous(), conj=False).transpose(-1, -2).contiguous()
        M_kv = quat_act_so3(u_k[:, :, t].unsqueeze(2), M_v, conj=False)
        M_minus = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1) * M_kv
        pred = torch.einsum("bhvk,bhk->bhv", M_minus, k[:, :, t])
        M = M_minus + torch.einsum("bhv,bhk->bhvk", beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred), k[:, :, t])
        y_lab.append(torch.einsum("bhvk,bhk->bhv", M, q[:, :, t]))
    y_lab = torch.stack(y_lab, dim=2)

    # Unmodified GDN in conjugated reference frame
    q_t = quat_act_so3(g_k, q, conj=True)
    k_t = quat_act_so3(g_k, k, conj=True)
    v_t = quat_act_so3(g_v, v, conj=True)
    y_tilde, M_tilde = gated_deltanet_recurrence(q_t, k_t, v_t, alpha, beta, return_final_state=True)
    y_red = quat_act_so3(g_v, y_tilde, conj=False)

    # Check both retrieval and final memory conjugation M == T_{G_v} M_tilde T_{G_k}^T
    M_recon = quat_act_so3(g_v[:, :, -1].unsqueeze(2), M_tilde.transpose(-1, -2).contiguous(), conj=False).transpose(-1, -2).contiguous()
    M_recon = quat_act_so3(g_k[:, :, -1].unsqueeze(2), M_recon, conj=False)

    assert (y_lab - y_red).abs().max().item() < 1e-13
    assert (M - M_recon).abs().max().item() < 1e-13


@pytest.mark.parametrize("covariant_v", [True, False])
@pytest.mark.parametrize("step_map", ["exp", "cayley2"])
def test_gauge_rope_parallel_vs_t1_decode_parity(covariant_v: bool, step_map: str):
    torch.manual_seed(0)
    layer = GaugeRoPELayer(d_model=64, n_heads=4, n_vault_heads=1, covariant_v=covariant_v, step_map=step_map).eval()
    x = torch.randn(2, 18, 64)
    with torch.no_grad():
        y_par = layer(x)
        cache = layer.allocate_cache(2, 24, x.device, x.dtype)
        y_dec = torch.cat([layer.step_decode(x[:, t : t + 1], cache)[0] for t in range(18)], dim=1)
    assert (y_par - y_dec).abs().max().item() < 1e-5
    assert cache.length == 18


@pytest.mark.parametrize("mode", ["plain", "so2_qk", "qk_only", "v_only", "bimod", "rolesplit"])
def test_gauge_gdn_parallel_vs_t1_decode_parity(mode: str):
    torch.manual_seed(1)
    layer = GaugeGDNLayer(d_model=64, n_heads=4, mode=mode, slow_alpha_heads=1).eval()
    x = torch.randn(2, 18, 64)
    with torch.no_grad():
        y_par = layer(x, use_fla=False)
        state = layer.allocate_state(2, x.device, x.dtype)
        y_dec = torch.cat([layer.step_decode(x[:, t : t + 1], state)[0] for t in range(18)], dim=1)
    assert (y_par - y_dec).abs().max().item() < 1e-5
    # Verify O(1) state size is independent of T
    assert state.allocated_bytes() == (
        2 * 4 * 16 * 16 * 4
        + (0 if state.g_k is None else state.g_k.nelement() * 4)
        + (0 if state.g_v is None else state.g_v.nelement() * 4)
        + (0 if state.theta_k is None else state.theta_k.nelement() * 4)
    )


def test_exact_causality_softmax_and_linear():
    """Perturbing token `t_cut` must produce EXACT 0.0 change for all earlier outputs `t < t_cut`."""
    torch.manual_seed(9)
    x1 = torch.randn(2, 12, 64)
    x2 = x1.clone()
    x2[:, 7:, :] += 5.0
    for layer in (
        GaugeRoPELayer(64, 4, n_vault_heads=1).eval(),
        GaugeGDNLayer(64, 4, mode="v_only").eval(),
        GaugeGDNLayer(64, 4, mode="rolesplit").eval(),
    ):
        with torch.no_grad():
            y1 = layer(x1)
            y2 = layer(x2)
        assert (y1[:, :7] - y2[:, :7]).abs().max().item() == 0.0


def test_step_decode_dict_ko_u1_side_k_parity():
    """Verify `GaugeGDNLayer.step_decode` uses `side='k'` for K-side under dict-based `ko_u1`."""
    torch.manual_seed(17)
    for mode in ("rolesplit", "bimod"):
        layer = GaugeGDNLayer(d_model=64, n_heads=4, mode=mode).eval()
        u1_k = F.normalize(torch.randn(1, layer.n_qk, 1, layer.b4, 3), dim=-1)
        u1_v = F.normalize(torch.randn(1, layer.n_v, 1, layer.b4, 3), dim=-1)
        layer.ko_mode = "abelianize_rank1"
        layer.ko_u1 = {"k": u1_k, "v": u1_v}
        x = torch.randn(2, 12, 64)
        with torch.no_grad():
            y_par = layer(x, use_fla=False)
            state = layer.allocate_state(2, x.device, x.dtype, state_dtype=torch.float32)
            y_dec = torch.cat([layer.step_decode(x[:, t : t + 1], state)[0] for t in range(12)], dim=1)
        assert (y_par - y_dec).abs().max().item() < 1e-5


def test_gqa_gauge_rope_and_fused_pair_parity():
    """Verify `16:4`-style GQA `GaugeRoPELayer` parallel-vs-decode parity + fused Q+K pair VJP."""
    torch.manual_seed(23)
    layer = GaugeRoPELayer(d_model=64, n_heads=4, n_kv_heads=2, n_vault_heads=1, covariant_v=True).eval()
    x = torch.randn(2, 14, 64)
    with torch.no_grad():
        y_par = layer(x)
        cache = layer.allocate_cache(2, 20, x.device, x.dtype)
        y_dec = torch.cat([layer.step_decode(x[:, t : t + 1], cache)[0] for t in range(14)], dim=1)
    assert (y_par - y_dec).abs().max().item() < 1e-5

    # StandardRoPELayer static decode smoke check
    std = StandardRoPELayer(d_model=64, n_heads=4, n_kv_heads=2).eval()
    c_std = std.allocate_cache(2, 8, x.device, x.dtype)
    c_std.k_cache.zero_()
    c_std.v_cache.zero_()
    with torch.no_grad():
        out_s = std.step_decode_static(x[:, :1], c_std.k_cache, c_std.v_cache, write_idx=3)
    assert out_s.shape == (2, 1, 64)

    # Fused Q+K pair matches independent calls in fwd + bwd
    g = parallel_quat_scan(quat_exp(torch.randn(2, 2, 6, 4, 3, dtype=torch.float64) * 0.4)).requires_grad_(True)
    q = torch.randn(2, 2, 6, 16, dtype=torch.float64, requires_grad=True)
    k = torch.randn(2, 2, 6, 16, dtype=torch.float64, requires_grad=True)
    yq, yk = fast_quat_act_so3_pair(g, q, k, conj=True)
    (yq.pow(2).sum() + 0.7 * yk.pow(2).sum()).backward()
    dg_p, dq_p, dk_p = g.grad.clone(), q.grad.clone(), k.grad.clone()

    g2 = g.detach().clone().requires_grad_(True)
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    yq2 = quat_act_so3(g2, q2, conj=True)
    yk2 = quat_act_so3(g2, k2, conj=True)
    (yq2.pow(2).sum() + 0.7 * yk2.pow(2).sum()).backward()
    assert (yq - yq2).abs().max().item() < 1e-13
    assert (yk - yk2).abs().max().item() < 1e-13
    assert (dg_p - g2.grad).abs().max().item() < 1e-13
    assert (dq_p - q2.grad).abs().max().item() < 1e-13
    assert (dk_p - k2.grad).abs().max().item() < 1e-13


def test_step_decode_mutates_holonomy_buffers_inplace():
    """Verify `GaugeGDNLayer.step_decode` mutates `g_k`, `g_v`, `theta_k`, and `M_tilde` in-place for CUDAGraphs."""
    torch.manual_seed(31)
    x = torch.randn(2, 1, 64)
    for mode in ("so2_qk", "qk_only", "v_only", "bimod", "rolesplit"):
        layer = GaugeGDNLayer(d_model=64, n_heads=4, mode=mode).eval()
        state = layer.allocate_state(2, x.device, x.dtype, state_dtype=torch.float32)
        ptrs_before = (
            state.M_tilde.data_ptr(),
            None if state.g_k is None else state.g_k.data_ptr(),
            None if state.g_v is None else state.g_v.data_ptr(),
            None if state.theta_k is None else state.theta_k.data_ptr(),
        )
        gk_old = None if state.g_k is None else state.g_k.clone()
        gv_old = None if state.g_v is None else state.g_v.clone()
        th_old = None if state.theta_k is None else state.theta_k.clone()
        with torch.no_grad():
            layer.step_decode(x, state)
        ptrs_after = (
            state.M_tilde.data_ptr(),
            None if state.g_k is None else state.g_k.data_ptr(),
            None if state.g_v is None else state.g_v.data_ptr(),
            None if state.theta_k is None else state.theta_k.data_ptr(),
        )
        assert ptrs_before == ptrs_after, f"Buffer reallocated instead of in-place update for mode={mode}"
        if gk_old is not None:
            assert (state.g_k - gk_old).abs().max().item() > 1e-6
        if gv_old is not None:
            assert (state.g_v - gv_old).abs().max().item() > 1e-6
        if th_old is not None:
            assert (state.theta_k - th_old).abs().max().item() > 1e-6


def test_gate_only_prenorm_controls_matched_params_and_finite():
    """Verify gate-only pre-norm controls add zero parameters (identical d_ff) and run cleanly."""
    from gauge_seq.panorama_symmetric import SymmetricPanoramaWorldModel

    torch.manual_seed(37)
    for base_arm, ctrl_arm in (
        ("gdn_pure", "gdn_pure_gate_prenorm"),
        ("deltaproduct2_pure", "deltaproduct2_pure_gate_prenorm"),
    ):
        m_base = SymmetricPanoramaWorldModel(arm=base_arm, latent_dim=64, d_model=64, n_heads=4, n_layers=2, base_d_ff=128)
        m_ctrl = SymmetricPanoramaWorldModel(arm=ctrl_arm, latent_dim=64, d_model=64, n_heads=4, n_layers=2, base_d_ff=128)
        assert m_base.d_ff == m_ctrl.d_ff
        assert m_base.count_parameters() == m_ctrl.count_parameters()
        z = torch.randn(2, 10, 64)
        is_obs = torch.ones(2, 10)
        is_obs[:, 5:] = 0.0
        dw = torch.randn(2, 10, 3) * 0.2
        out = m_ctrl(z, is_obs, dw, use_fla=False)
        assert out.shape == (2, 10, 64) and torch.isfinite(out).all()
        out.pow(2).mean().backward()
        assert all(torch.isfinite(p.grad).all() for p in m_ctrl.parameters() if p.grad is not None)
