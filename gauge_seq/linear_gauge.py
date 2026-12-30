"""O(1) Two-Sided & Role-Split Non-Abelian Gauge Gated DeltaNet (`GaugeGDNLayer`).

Reduces left/right covariant SO(3)+1 delta-rule memory identically to 100% unmodified
`fla.ops.gated_delta_rule.chunk_gated_delta_rule` via Proposition 1 frame conjugation:
    M_tilde_t = T_{(G_t^V)^*} M_t T_{G_t^K}.

Supports:
- Parallel chunked forward via unmodified FLA on CUDA (exact PyTorch fallback on CPU/fp64).
- Exact O(1) `T = 1` recurrent decode (`step_decode`) maintaining only fixed `(B, H, Dv, Dk)`
  matrix state + `(B, H, 1, B4, 4)` running holonomies, verified to `< 1e-5` parity vs. parallel forward.
- Operating modes: `'plain'`, `'v_only'`, `'qk_only'`, `'bimod'`, `'rolesplit'`, `'so2_qk'`,
  `'so2_v_graded'`, `'so2_v_full'`.
- Optional Slow-Alpha protection (`alpha_slow in [0.998, 1.0]`) against hybrid Alpha-Collapse Lockout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quat_ops import (
    apply_ko_omega,
    apply_so2_full,
    apply_so2_graded,
    deltaproduct2_recurrence,
    gated_deltanet_recurrence,
    parallel_quat_scan,
    quat_cayley2,
    quat_exp,
    quat_mul,
    quat_normalize,
    smooth_norm_clamp,
)
from .triton_quat import fast_quat_act_so3, fast_quat_act_so3_pair, fast_quat_exp_scan

try:
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk_gdn

    HAS_FLA = True
except Exception:
    _fla_chunk_gdn = None
    HAS_FLA = False


def run_unmodified_gdn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_alpha: torch.Tensor,
    beta: torch.Tensor,
    use_fla: bool = True,
    return_final_state: bool = False,
) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
    """Run 100% unmodified `fla.ops.gated_delta_rule.chunk_gated_delta_rule` on CUDA (PyTorch ref on CPU)."""
    if use_fla and HAS_FLA and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16, torch.float32):
        orig_dtype = q.dtype
        work_dtype = torch.bfloat16 if orig_dtype == torch.float32 else orig_dtype
        qf = q.transpose(1, 2).contiguous().to(work_dtype)
        kf = k.transpose(1, 2).contiguous().to(work_dtype)
        vf = v.transpose(1, 2).contiguous().to(work_dtype)
        gf = log_alpha.transpose(1, 2).contiguous().float()
        bf = beta.transpose(1, 2).contiguous().to(work_dtype)
        o_fla, st = _fla_chunk_gdn(
            q=qf,
            k=kf,
            v=vf,
            g=gf,
            beta=bf,
            scale=1.0,
            output_final_state=return_final_state,
        )
        out = o_fla.transpose(1, 2).contiguous().to(orig_dtype)
        if return_final_state:
            return out, st.transpose(-1, -2).contiguous().to(orig_dtype)
        return out

    return gated_deltanet_recurrence(
        q, k, v, torch.exp(log_alpha.float()), beta, return_final_state=return_final_state
    )


def run_deltaproduct2_fla(
    q: torch.Tensor,
    k1: torch.Tensor,
    v1: torch.Tensor,
    beta1: torch.Tensor,
    k2: torch.Tensor,
    v2: torch.Tensor,
    beta2: torch.Tensor,
    log_alpha: torch.Tensor,
    use_fla: bool = True,
) -> torch.Tensor:
    """Exact 2-step DeltaProduct(2) via 2x-interleaved unmodified FLA."""
    if use_fla and HAS_FLA and q.is_cuda:
        B, H, T, Dh = q.shape
        q2 = torch.stack([q, q], dim=3).reshape(B, H, 2 * T, Dh)
        k_int = torch.stack([k1, k2], dim=3).reshape(B, H, 2 * T, Dh)
        v_int = torch.stack([v1, v2], dim=3).reshape(B, H, 2 * T, Dh)
        b_int = torch.stack([beta1, beta2], dim=3).reshape(B, H, 2 * T)
        g_int = torch.stack([log_alpha, torch.zeros_like(log_alpha)], dim=3).reshape(B, H, 2 * T)
        o_int = run_unmodified_gdn(q2, k_int, v_int, g_int, b_int, use_fla=True)
        return o_int[:, :, 1::2, :]
    return deltaproduct2_recurrence(q, k1, v1, beta1, k2, v2, beta2, torch.exp(log_alpha.float()))


@dataclass
class GaugeGDNState:
    """Fixed O(1) recurrent state for `T = 1` autoregressive decoding."""

    M_tilde: torch.Tensor                 # (B, H, Dh, Dh) reference-frame delta matrix
    g_k: Optional[torch.Tensor] = None    # (B, H_k, 1, B4, 4)
    g_v: Optional[torch.Tensor] = None    # (B, H_v, 1, B4, 4)
    theta_k: Optional[torch.Tensor] = None  # (B, H, 1, B4) for SO(2) QK
    theta_v: Optional[torch.Tensor] = None  # (B, H, 1, B4 or Dh//2) for SO(2) V-only

    def allocated_bytes(self) -> int:
        total = self.M_tilde.element_size() * self.M_tilde.nelement()
        for t in (self.g_k, self.g_v, self.theta_k, self.theta_v):
            if t is not None:
                total += t.element_size() * t.nelement()
        return total


class GaugeGDNLayer(nn.Module):
    """Two-Sided & Role-Split SO(3)+1 Gated DeltaNet inside 100% unmodified FLA."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        mode: str = "v_only",
        step_map: str = "exp",
        max_angle: float = 2.5,
        half_angle: bool = True,
        slow_alpha_heads: int = 0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 4 == 0
        self.b4 = self.d_head // 4
        self.mode = mode
        self.step_map = step_map
        self.max_angle = max_angle
        self.half_angle = half_angle
        self.slow_alpha_heads = slow_alpha_heads

        # Role-split head counts (vault, qk, v)
        if mode == "rolesplit":
            nv = max(1, n_heads // 4)
            rem = n_heads - nv
            nqk = rem // 2
            nvo = rem - nqk
            self.n_vault, self.n_qk, self.n_v = nv, nqk, nvo
        elif mode == "qk_only":
            self.n_vault, self.n_qk, self.n_v = 0, n_heads, 0
        elif mode == "v_only":
            self.n_vault, self.n_qk, self.n_v = 0, 0, n_heads
        elif mode == "bimod":
            self.n_vault, self.n_qk, self.n_v = 0, n_heads, n_heads
        elif mode in ("plain", "so2_qk", "so2_v_graded", "so2_v_full"):
            self.n_vault, self.n_qk, self.n_v = n_heads, 0, 0
        else:
            raise ValueError(f"Unknown GaugeGDNLayer mode: {mode}")

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)

        if self.n_qk > 0:
            self.omega_k_proj = nn.Linear(d_model, self.n_qk * self.b4 * 3, bias=False)
            nn.init.normal_(self.omega_k_proj.weight, std=0.02)
        if self.n_v > 0:
            self.omega_v_proj = nn.Linear(d_model, self.n_v * self.b4 * 3, bias=False)
            nn.init.normal_(self.omega_v_proj.weight, std=0.02)
        if mode == "so2_qk":
            # Algebraic 4*atan(w/2) phase step (non-saturating, avoids 2.5*tanh trap)
            self.theta_proj = nn.Linear(d_model, n_heads * self.b4, bias=False)
            nn.init.normal_(self.theta_proj.weight, std=0.02)
        elif mode == "so2_v_graded":
            self.theta_v_proj = nn.Linear(d_model, n_heads * self.b4, bias=False)
            nn.init.normal_(self.theta_v_proj.weight, std=0.02)
        elif mode == "so2_v_full":
            self.theta_v_proj = nn.Linear(d_model, n_heads * (self.d_head // 2), bias=False)
            nn.init.normal_(self.theta_v_proj.weight, std=0.02)

        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.ko_mode: Optional[str] = None
        self.ko_u1: Optional[object] = None  # Tensor or {"k": Tensor, "v": Tensor}
        self._last_omega: Optional[Dict[str, torch.Tensor]] = None

    def _compute_gates(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        raw_a = self.alpha_proj(x_norm).transpose(1, 2).float()
        if self.slow_alpha_heads > 0:
            # Protect last `slow_alpha_heads` from Alpha-Collapse Lockout: alpha in [0.998, 1.0]
            k_s = self.slow_alpha_heads
            a_fast = -F.softplus(-raw_a[:, :-k_s])
            a_slow = torch.log(0.998 + 0.002 * torch.sigmoid(raw_a[:, -k_s:]))
            log_alpha = torch.cat([a_fast, a_slow], dim=1)
        else:
            log_alpha = -F.softplus(-raw_a)
        beta = 2.0 * torch.sigmoid(self.beta_proj(x_norm).transpose(1, 2).float())
        return log_alpha, beta

    def _proj_omega(self, proj: nn.Linear, x_gauge: torch.Tensor, n_h: int, side: str = "v") -> torch.Tensor:
        B, T, _ = x_gauge.shape
        raw = proj(x_gauge).view(B, T, n_h, self.b4, 3).permute(0, 2, 1, 3, 4).contiguous()
        omega = smooth_norm_clamp(raw, max_norm=self.max_angle) if self.step_map == "exp" else raw
        u1 = self.ko_u1.get(side) if isinstance(self.ko_u1, dict) else self.ko_u1
        return apply_ko_omega(omega, self.ko_mode, u1)

    def _scan_omega(self, omega: torch.Tensor) -> torch.Tensor:
        if self.step_map == "exp":
            return fast_quat_exp_scan(omega, half_angle=self.half_angle)
        if self.step_map == "cayley2":
            return parallel_quat_scan(quat_cayley2(omega.float()))
        raise ValueError(f"Unknown step_map: {self.step_map}")

    def forward(
        self,
        x_norm: torch.Tensor,
        x_gauge: Optional[torch.Tensor] = None,
        use_fla: bool = True,
    ) -> torch.Tensor:
        B, T, D = x_norm.shape
        xg = x_norm if x_gauge is None else x_gauge
        q, k, v = self.qkv(x_norm).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k), p=2.0, dim=-1, eps=1e-6)
        v = F.silu(v)
        log_alpha, beta = self._compute_gates(x_norm)

        g_v: Optional[torch.Tensor] = None
        th_v: Optional[torch.Tensor] = None
        self._last_omega = {}
        if self.mode == "plain":
            q_t, k_t, v_t = q, k, v
        elif self.mode == "so2_qk":
            d_th = 4.0 * torch.atan(0.5 * self.theta_proj(xg).view(B, T, self.n_heads, self.b4).permute(0, 2, 1, 3).float())
            th = torch.cumsum(d_th, dim=2)
            q_t = apply_so2_graded(th, q, conj=True)
            k_t = apply_so2_graded(th, k, conj=True)
            v_t = v
        elif self.mode == "so2_v_graded":
            d_th = 4.0 * torch.atan(0.5 * self.theta_v_proj(xg).view(B, T, self.n_heads, self.b4).permute(0, 2, 1, 3).float())
            th_v = torch.cumsum(d_th, dim=2)
            q_t, k_t = q, k
            v_t = apply_so2_graded(th_v, v, conj=True)
        elif self.mode == "so2_v_full":
            n_pairs = self.d_head // 2
            d_th = 4.0 * torch.atan(0.5 * self.theta_v_proj(xg).view(B, T, self.n_heads, n_pairs).permute(0, 2, 1, 3).float())
            th_v = torch.cumsum(d_th, dim=2)
            q_t, k_t = q, k
            v_t = apply_so2_full(th_v, v, conj=True)
        elif self.mode == "qk_only":
            wk = self._proj_omega(self.omega_k_proj, xg, self.n_qk, side="k")
            self._last_omega["k"] = wk.detach()
            g_k = self._scan_omega(wk)
            q_t, k_t = fast_quat_act_so3_pair(g_k, q, k, conj=True)
            v_t = v
        elif self.mode == "v_only":
            wv = self._proj_omega(self.omega_v_proj, xg, self.n_v, side="v")
            self._last_omega["v"] = wv.detach()
            g_v = self._scan_omega(wv)
            q_t, k_t = q, k
            v_t = fast_quat_act_so3(g_v, v, conj=True)
        elif self.mode == "bimod":
            wk = self._proj_omega(self.omega_k_proj, xg, self.n_qk, side="k")
            wv = self._proj_omega(self.omega_v_proj, xg, self.n_v, side="v")
            self._last_omega["k"], self._last_omega["v"] = wk.detach(), wv.detach()
            g_k = self._scan_omega(wk)
            g_v = self._scan_omega(wv)
            q_t, k_t = fast_quat_act_so3_pair(g_k, q, k, conj=True)
            v_t = fast_quat_act_so3(g_v, v, conj=True)
        elif self.mode == "rolesplit":
            nv, nqk = self.n_vault, self.n_qk
            wk = self._proj_omega(self.omega_k_proj, xg, nqk, side="k")
            wv = self._proj_omega(self.omega_v_proj, xg, self.n_v, side="v")
            self._last_omega["k"], self._last_omega["v"] = wk.detach(), wv.detach()
            g_k = self._scan_omega(wk)
            g_v = self._scan_omega(wv)
            q_qk, k_qk = fast_quat_act_so3_pair(g_k, q[:, nv : nv + nqk], k[:, nv : nv + nqk], conj=True)
            v_vo = fast_quat_act_so3(g_v, v[:, nv + nqk :], conj=True)
            q_t = torch.cat([q[:, :nv], q_qk, q[:, nv + nqk :]], dim=1)
            k_t = torch.cat([k[:, :nv], k_qk, k[:, nv + nqk :]], dim=1)
            v_t = torch.cat([v[:, : nv + nqk], v_vo], dim=1)

        y_tilde = run_unmodified_gdn(q_t, k_t, v_t, log_alpha, beta, use_fla=use_fla)

        if self.mode in ("v_only", "bimod"):
            assert g_v is not None
            y = fast_quat_act_so3(g_v, y_tilde, conj=False)
        elif self.mode == "so2_v_graded":
            assert th_v is not None
            y = apply_so2_graded(th_v, y_tilde, conj=False)
        elif self.mode == "so2_v_full":
            assert th_v is not None
            y = apply_so2_full(th_v, y_tilde, conj=False)
        elif self.mode == "rolesplit":
            assert g_v is not None
            split_idx = self.n_vault + self.n_qk
            y_vo = fast_quat_act_so3(g_v, y_tilde[:, split_idx:], conj=False)
            y = torch.cat([y_tilde[:, :split_idx], y_vo], dim=1)
        else:
            y = y_tilde

        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))

    def allocate_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        state_dtype: Optional[torch.dtype] = None,
    ) -> GaugeGDNState:
        m_dtype = dtype if state_dtype is None else state_dtype
        M_tilde = torch.zeros((batch_size, self.n_heads, self.d_head, self.d_head), device=device, dtype=m_dtype)
        g_k = None
        g_v = None
        theta_k = None
        theta_v = None
        if self.n_qk > 0:
            g_k = torch.zeros((batch_size, self.n_qk, 1, self.b4, 4), device=device, dtype=torch.float32)
            g_k[..., 0] = 1.0
        if self.n_v > 0:
            g_v = torch.zeros((batch_size, self.n_v, 1, self.b4, 4), device=device, dtype=torch.float32)
            g_v[..., 0] = 1.0
        if self.mode == "so2_qk":
            theta_k = torch.zeros((batch_size, self.n_heads, 1, self.b4), device=device, dtype=torch.float32)
        elif self.mode == "so2_v_graded":
            theta_v = torch.zeros((batch_size, self.n_heads, 1, self.b4), device=device, dtype=torch.float32)
        elif self.mode == "so2_v_full":
            theta_v = torch.zeros((batch_size, self.n_heads, 1, self.d_head // 2), device=device, dtype=torch.float32)
        return GaugeGDNState(M_tilde=M_tilde, g_k=g_k, g_v=g_v, theta_k=theta_k, theta_v=theta_v)

    def _step_quat(self, proj: nn.Linear, xg_1: torch.Tensor, n_h: int, g_prev: torch.Tensor, side: str = "v") -> torch.Tensor:
        omega = self._proj_omega(proj, xg_1, n_h, side=side).float()
        u = quat_exp(omega, half_angle=self.half_angle) if self.step_map == "exp" else quat_cayley2(omega)
        return quat_normalize(quat_mul(u, g_prev))

    def step_decode(
        self,
        x_norm_1: torch.Tensor,
        state: GaugeGDNState,
        x_gauge_1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, GaugeGDNState]:
        """Exact O(1) single-token `T = 1` autoregressive recurrent decode."""
        B, T, D = x_norm_1.shape
        assert T == 1
        xg = x_norm_1 if x_gauge_1 is None else x_gauge_1
        q, k, v = self.qkv(x_norm_1).view(B, 1, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k), p=2.0, dim=-1, eps=1e-6)
        v = F.silu(v)
        log_alpha, beta = self._compute_gates(x_norm_1)

        if self.mode == "plain":
            q_t, k_t, v_t = q, k, v
        elif self.mode == "so2_qk":
            assert state.theta_k is not None
            d_th = 4.0 * torch.atan(0.5 * self.theta_proj(xg).view(B, 1, self.n_heads, self.b4).permute(0, 2, 1, 3).float())
            if torch.is_grad_enabled():
                state.theta_k = state.theta_k + d_th
            else:
                state.theta_k.add_(d_th)
            q_t = apply_so2_graded(state.theta_k, q, conj=True)
            k_t = apply_so2_graded(state.theta_k, k, conj=True)
            v_t = v
        elif self.mode == "so2_v_graded":
            assert state.theta_v is not None
            d_th = 4.0 * torch.atan(0.5 * self.theta_v_proj(xg).view(B, 1, self.n_heads, self.b4).permute(0, 2, 1, 3).float())
            if torch.is_grad_enabled():
                state.theta_v = state.theta_v + d_th
            else:
                state.theta_v.add_(d_th)
            q_t, k_t = q, k
            v_t = apply_so2_graded(state.theta_v, v, conj=True)
        elif self.mode == "so2_v_full":
            assert state.theta_v is not None
            n_pairs = self.d_head // 2
            d_th = 4.0 * torch.atan(0.5 * self.theta_v_proj(xg).view(B, 1, self.n_heads, n_pairs).permute(0, 2, 1, 3).float())
            if torch.is_grad_enabled():
                state.theta_v = state.theta_v + d_th
            else:
                state.theta_v.add_(d_th)
            q_t, k_t = q, k
            v_t = apply_so2_full(state.theta_v, v, conj=True)
        elif self.mode == "qk_only":
            assert state.g_k is not None
            g_k_new = self._step_quat(self.omega_k_proj, xg, self.n_qk, state.g_k, side="k")
            if torch.is_grad_enabled():
                state.g_k = g_k_new
            else:
                state.g_k.copy_(g_k_new)
            q_t, k_t = fast_quat_act_so3_pair(state.g_k, q, k, conj=True)
            v_t = v
        elif self.mode == "v_only":
            assert state.g_v is not None
            g_v_new = self._step_quat(self.omega_v_proj, xg, self.n_v, state.g_v, side="v")
            if torch.is_grad_enabled():
                state.g_v = g_v_new
            else:
                state.g_v.copy_(g_v_new)
            q_t, k_t = q, k
            v_t = fast_quat_act_so3(state.g_v, v, conj=True)
        elif self.mode == "bimod":
            assert state.g_k is not None and state.g_v is not None
            g_k_new = self._step_quat(self.omega_k_proj, xg, self.n_qk, state.g_k, side="k")
            g_v_new = self._step_quat(self.omega_v_proj, xg, self.n_v, state.g_v, side="v")
            if torch.is_grad_enabled():
                state.g_k = g_k_new
                state.g_v = g_v_new
            else:
                state.g_k.copy_(g_k_new)
                state.g_v.copy_(g_v_new)
            q_t, k_t = fast_quat_act_so3_pair(state.g_k, q, k, conj=True)
            v_t = fast_quat_act_so3(state.g_v, v, conj=True)
        elif self.mode == "rolesplit":
            assert state.g_k is not None and state.g_v is not None
            nv, nqk = self.n_vault, self.n_qk
            g_k_new = self._step_quat(self.omega_k_proj, xg, nqk, state.g_k, side="k")
            g_v_new = self._step_quat(self.omega_v_proj, xg, self.n_v, state.g_v, side="v")
            if torch.is_grad_enabled():
                state.g_k = g_k_new
                state.g_v = g_v_new
            else:
                state.g_k.copy_(g_k_new)
                state.g_v.copy_(g_v_new)
            q_qk, k_qk = fast_quat_act_so3_pair(state.g_k, q[:, nv : nv + nqk], k[:, nv : nv + nqk], conj=True)
            v_vo = fast_quat_act_so3(state.g_v, v[:, nv + nqk :], conj=True)
            q_t = torch.cat([q[:, :nv], q_qk, q[:, nv + nqk :]], dim=1)
            k_t = torch.cat([k[:, :nv], k_qk, k[:, nv + nqk :]], dim=1)
            v_t = torch.cat([v[:, : nv + nqk], v_vo], dim=1)

        # Exact single-step O(1) delta update in reference frame (float32 accum for stability)
        work_dtype = torch.float64 if q_t.dtype == torch.float64 else torch.float32
        alpha = torch.exp(log_alpha[:, :, 0]).to(work_dtype).unsqueeze(-1).unsqueeze(-1)
        b = beta[:, :, 0].to(work_dtype).unsqueeze(-1)
        M_prev = alpha * state.M_tilde.to(work_dtype)
        kt = k_t[:, :, 0].to(work_dtype)
        vt = v_t[:, :, 0].to(work_dtype)
        qt = q_t[:, :, 0].to(work_dtype)
        pred = torch.einsum("bhvk,bhk->bhv", M_prev, kt)
        M_new = M_prev + torch.einsum("bhv,bhk->bhvk", b * (vt - pred), kt)
        y_tilde = torch.einsum("bhvk,bhk->bhv", M_new, qt).unsqueeze(2).to(q_t.dtype)
        state.M_tilde.copy_(M_new.to(state.M_tilde.dtype))

        if self.mode in ("v_only", "bimod"):
            assert state.g_v is not None
            y = fast_quat_act_so3(state.g_v, y_tilde, conj=False)
        elif self.mode == "so2_v_graded":
            assert state.theta_v is not None
            y = apply_so2_graded(state.theta_v, y_tilde, conj=False)
        elif self.mode == "so2_v_full":
            assert state.theta_v is not None
            y = apply_so2_full(state.theta_v, y_tilde, conj=False)
        elif self.mode == "rolesplit":
            assert state.g_v is not None
            split_idx = self.n_vault + self.n_qk
            y_vo = fast_quat_act_so3(state.g_v, y_tilde[:, split_idx:], conj=False)
            y = torch.cat([y_tilde[:, :split_idx], y_vo], dim=1)
        else:
            y = y_tilde

        return self.o_proj(y.transpose(1, 2).contiguous().view(B, 1, D)), state
