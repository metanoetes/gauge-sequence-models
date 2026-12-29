"""O(T) Non-Abelian Gauge Attention (`GaugeRoPELayer`) Inside 100% Unmodified SDPA / FlashAttention.

Supports:
- Parallel sequence forward (`forward`) via unmodified `F.scaled_dot_product_attention(..., is_causal=True)`.
- Exact write-once KV cache (`prefill` + `step_decode`) for `T = 1` inference benchmarking and exact
  parallel-vs-autoregressive parity verification.
- Role-split Vault (`no gauge`) + Non-Abelian `SO(3)+1` heads with toggleable covariant Value transport.
- Both `quat_exp` (`half_angle=True` default) and `quat_cayley2` step maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .quat_ops import (
    apply_ko_omega,
    parallel_quat_scan,
    quat_cayley2,
    quat_exp,
    quat_mul,
    quat_normalize,
    smooth_norm_clamp,
)
from .triton_quat import fast_quat_act_so3, fast_quat_act_so3_pair, fast_quat_exp_scan


@dataclass
class GaugeRoPECache:
    """Write-once KV cache + running `O(1)` holonomy `g_last` for `T=1` decode."""

    k_cache: torch.Tensor  # (B, H, max_T, Dh)
    v_cache: torch.Tensor  # (B, H, max_T, Dh)
    g_last: torch.Tensor   # (B, H_na, 1, B4, 4)
    length: int = 0

    def allocated_bytes(self) -> int:
        return (
            self.k_cache.element_size() * self.k_cache.nelement()
            + self.v_cache.element_size() * self.v_cache.nelement()
            + self.g_last.element_size() * self.g_last.nelement()
        )


class GaugeRoPELayer(nn.Module):
    """Non-Abelian SO(3)+1 Softmax Attention inside 100% unmodified SDPA with write-once KV cache."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_vault_heads: int = 0,
        covariant_v: bool = True,
        step_map: str = "exp",
        max_angle: float = 2.5,
        half_angle: bool = True,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 4 == 0
        self.b4 = self.d_head // 4
        self.n_vault = n_vault_heads
        self.n_na = n_heads - n_vault_heads
        assert self.n_na > 0
        self.covariant_v = covariant_v
        self.step_map = step_map
        self.max_angle = max_angle
        self.half_angle = half_angle

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.omega_proj = nn.Linear(d_model, self.n_na * self.b4 * 3, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.omega_proj.weight, std=0.02)

        self.ko_mode: Optional[str] = None
        self.ko_u1: Optional[torch.Tensor] = None
        self._last_omega: Optional[Dict[str, torch.Tensor]] = None

    def _compute_omega(self, x_gauge: torch.Tensor) -> torch.Tensor:
        B, T, _ = x_gauge.shape
        raw = self.omega_proj(x_gauge).view(B, T, self.n_na, self.b4, 3).permute(0, 2, 1, 3, 4).contiguous()
        omega = smooth_norm_clamp(raw, max_norm=self.max_angle) if self.step_map == "exp" else raw
        return apply_ko_omega(omega, self.ko_mode, self.ko_u1)

    def _scan_holonomy(self, omega: torch.Tensor) -> torch.Tensor:
        if self.step_map == "exp":
            return fast_quat_exp_scan(omega, half_angle=self.half_angle)
        if self.step_map == "cayley2":
            return parallel_quat_scan(quat_cayley2(omega.float()))
        raise ValueError(f"Unknown step_map: {self.step_map}")

    def forward(
        self,
        x_norm: torch.Tensor,
        x_gauge: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x_norm.shape
        xg = x_norm if x_gauge is None else x_gauge
        q, k, v = self.qkv(x_norm).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)

        omega = self._compute_omega(xg)
        self._last_omega = {"na": omega.detach()}
        g = self._scan_holonomy(omega)

        nv = self.n_vault
        q_na, k_na = fast_quat_act_so3_pair(g, q[:, nv:], k[:, nv:], conj=True)
        v_na = fast_quat_act_so3(g, v[:, nv:], conj=True) if self.covariant_v else v[:, nv:]

        if nv > 0:
            q_all = torch.cat([q[:, :nv], q_na], dim=1)
            k_all = torch.cat([k[:, :nv], k_na], dim=1)
            v_all = torch.cat([v[:, :nv], v_na], dim=1)
        else:
            q_all, k_all, v_all = q_na, k_na, v_na

        out_raw = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=True)
        if self.covariant_v:
            out_na = fast_quat_act_so3(g, out_raw[:, nv:], conj=False)
            out = torch.cat([out_raw[:, :nv], out_na], dim=1) if nv > 0 else out_na
        else:
            out = out_raw

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))

    def allocate_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> GaugeRoPECache:
        k_cache = torch.empty((batch_size, self.n_heads, max_len, self.d_head), device=device, dtype=dtype)
        v_cache = torch.empty((batch_size, self.n_heads, max_len, self.d_head), device=device, dtype=dtype)
        g_last = torch.zeros((batch_size, self.n_na, 1, self.b4, 4), device=device, dtype=torch.float32)
        g_last[..., 0] = 1.0
        return GaugeRoPECache(k_cache=k_cache, v_cache=v_cache, g_last=g_last, length=0)

    def step_decode(
        self,
        x_norm_1: torch.Tensor,
        cache: GaugeRoPECache,
        x_gauge_1: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, GaugeRoPECache]:
        """Exact single-token `T = 1` autoregressive decode with write-once KV cache."""
        B, T, D = x_norm_1.shape
        assert T == 1
        xg = x_norm_1 if x_gauge_1 is None else x_gauge_1
        q, k, v = self.qkv(x_norm_1).view(B, 1, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)

        omega = self._compute_omega(xg).float()
        u = quat_exp(omega, half_angle=self.half_angle) if self.step_map == "exp" else quat_cayley2(omega)
        g_new = quat_normalize(quat_mul(u, cache.g_last))

        nv = self.n_vault
        q_na, k_na = fast_quat_act_so3_pair(g_new, q[:, nv:], k[:, nv:], conj=True)
        v_na = fast_quat_act_so3(g_new, v[:, nv:], conj=True) if self.covariant_v else v[:, nv:]

        if nv > 0:
            q_all = torch.cat([q[:, :nv], q_na], dim=1)
            k_all = torch.cat([k[:, :nv], k_na], dim=1)
            v_all = torch.cat([v[:, :nv], v_na], dim=1)
        else:
            q_all, k_all, v_all = q_na, k_na, v_na

        pos = cache.length
        cache.k_cache[:, :, pos : pos + 1, :] = k_all
        cache.v_cache[:, :, pos : pos + 1, :] = v_all
        cache.g_last = g_new
        cache.length = pos + 1

        k_valid = cache.k_cache[:, :, : cache.length, :]
        v_valid = cache.v_cache[:, :, : cache.length, :]
        out_raw = F.scaled_dot_product_attention(q_all, k_valid, v_valid, is_causal=False)
        if self.covariant_v:
            out_na = fast_quat_act_so3(g_new, out_raw[:, nv:], conj=False)
            out = torch.cat([out_raw[:, :nv], out_na], dim=1) if nv > 0 else out_na
        else:
            out = out_raw

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D)), cache
