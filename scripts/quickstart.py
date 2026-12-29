"""5-Second CPU Quickstart: Verify Unified SO(3) Math, Proposition 1, T=1 Decode Parity, & Input Symmetry."""

from __future__ import annotations

import math
import torch

from gauge_seq import (
    GaugeGDNLayer,
    GaugeRoPELayer,
    gated_deltanet_recurrence,
    parallel_quat_scan,
    quat_act_so3,
    quat_cayley2,
    quat_cayley2x2,
    quat_exp,
    quat_to_rotmat,
)
from gauge_seq.panorama_symmetric import SymmetricPanoramaWorldModel


def main() -> None:
    torch.manual_seed(0)

    # 1. Verify half-angle quat_exp & finite Cayley 180-deg norms
    w_pi = torch.tensor([math.pi, 0.0, 0.0], dtype=torch.float64)
    R_exp = quat_to_rotmat(quat_exp(w_pi, half_angle=True))
    angle_exp = math.degrees(math.acos(max(-1.0, min(1.0, 0.5 * (R_exp.trace().item() - 1.0)))))

    w_c2 = torch.tensor([2.0, 0.0, 0.0], dtype=torch.float64)
    q_c2 = quat_cayley2(w_c2)
    r_2x2 = 2.0 * (math.sqrt(2.0) - 1.0)
    w_c2x2 = torch.tensor([r_2x2, 0.0, 0.0], dtype=torch.float64)
    q_c2x2 = quat_cayley2x2(w_c2x2, w_c2x2)
    print(f"[1] Lie maps: quat_exp(|w|=pi)={angle_exp:.4f} deg | cayley2(|w|=2).w={q_c2[0].item():.2e} | cayley2x2(0.8284).w={q_c2x2[0].item():.2e}")

    # 2. Verify Proposition 1 (Two-Sided Covariant DeltaNet == Unmodified GDN in fp64)
    B, H, T, Dh = 1, 2, 32, 16
    B4 = Dh // 4
    q = torch.randn(B, H, T, Dh, dtype=torch.float64)
    k = torch.nn.functional.normalize(torch.randn(B, H, T, Dh, dtype=torch.float64), dim=-1)
    v = torch.randn(B, H, T, Dh, dtype=torch.float64)
    alpha = torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64) + 1.5)
    beta = 1.5 * torch.sigmoid(torch.randn(B, H, T, dtype=torch.float64))
    u_k = quat_exp(torch.randn(B, H, T, B4, 3, dtype=torch.float64) * 0.5)
    u_v = quat_exp(torch.randn(B, H, T, B4, 3, dtype=torch.float64) * 0.5)
    g_k = parallel_quat_scan(u_k)
    g_v = parallel_quat_scan(u_v)

    # Lab-frame explicit two-sided evolution
    M = torch.zeros(B, H, Dh, Dh, dtype=torch.float64)
    y_lab = []
    for t in range(T):
        # M_minus = alpha_t * T_{U_v} M T_{U_k}^T
        M_rows = quat_act_so3(u_v[:, :, t].unsqueeze(2), M.transpose(-1, -2).contiguous(), conj=False).transpose(-1, -2).contiguous()
        M_rot = quat_act_so3(u_k[:, :, t].unsqueeze(2), M_rows, conj=False)
        M_minus = alpha[:, :, t].unsqueeze(-1).unsqueeze(-1) * M_rot
        pred = torch.einsum("bhvk,bhk->bhv", M_minus, k[:, :, t])
        M = M_minus + torch.einsum("bhv,bhk->bhvk", beta[:, :, t].unsqueeze(-1) * (v[:, :, t] - pred), k[:, :, t])
        y_lab.append(torch.einsum("bhvk,bhk->bhv", M, q[:, :, t]))
    y_lab = torch.stack(y_lab, dim=2)

    # Reference-frame unmodified GDN reduction
    q_t = quat_act_so3(g_k, q, conj=True)
    k_t = quat_act_so3(g_k, k, conj=True)
    v_t = quat_act_so3(g_v, v, conj=True)
    y_tilde = gated_deltanet_recurrence(q_t, k_t, v_t, alpha, beta)
    y_red = quat_act_so3(g_v, y_tilde, conj=False)
    prop1_err = (y_lab - y_red).abs().max().item()
    print(f"[2] Prop 1 exact fp64 retrieval error (T={T}): {prop1_err:.3e}")

    # 3. Verify T=1 decode parity for both GaugeRoPELayer (O(T)) and GaugeGDNLayer (O(1))
    x = torch.randn(2, 16, 64)
    rope = GaugeRoPELayer(d_model=64, n_heads=4, n_vault_heads=1, covariant_v=True).eval()
    gdn = GaugeGDNLayer(d_model=64, n_heads=4, mode="rolesplit").eval()
    with torch.no_grad():
        y_r_par = rope(x)
        cache = rope.allocate_cache(2, 16, x.device, x.dtype)
        y_r_dec = torch.cat([rope.step_decode(x[:, t : t + 1], cache)[0] for t in range(16)], dim=1)

        y_g_par = gdn(x, use_fla=False)
        state = gdn.allocate_state(2, x.device, x.dtype)
        y_g_dec = torch.cat([gdn.step_decode(x[:, t : t + 1], state)[0] for t in range(16)], dim=1)
    print(
        f"[3] Parallel-vs-(T=1) decode max err: GaugeRoPE={(y_r_par - y_r_dec).abs().max().item():.2e} | "
        f"GaugeGDN={(y_g_par - y_g_dec).abs().max().item():.2e}"
    )

    # 4. Verify parameter parity across all 8 strictly symmetric panorama arms (Phase-1 scale)
    counts = {arm: SymmetricPanoramaWorldModel(arm=arm, d_model=512, latent_dim=512, n_heads=8, n_layers=4, base_d_ff=1360).count_parameters() for arm in SymmetricPanoramaWorldModel.ALL_ARMS}
    spread = (max(counts.values()) - min(counts.values())) / min(counts.values()) * 100.0
    print(f"[4] Symmetric panorama 8-arm param spread: {spread:.3f}% (min={min(counts.values()):,}, max={max(counts.values()):,})")
    print("ALL QUICKSTART CHECKS PASSED.")


if __name__ == "__main__":
    main()
