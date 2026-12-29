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
from typing import Dict, Optional, Tuple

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
    """Non-Abelian SO(3)+1 Softmax Attention inside 100% unmodified SDPA with write-once KV cache.

    Supports both MHA (`n_kv_heads=None` -> `n_kv_heads=n_heads`) and GQA (`n_kv_heads < n_heads`,
    e.g., `16:4` GQA with KV-group holonomy sharing).
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_vault_heads: int = 0,
        covariant_v: bool = True,
        step_map: str = "exp",
        max_angle: float = 2.5,
        half_angle: bool = True,
        n_kv_heads: Optional[int] = None,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        assert n_heads % self.n_kv_heads == 0
        self.gqa_groups = n_heads // self.n_kv_heads
        self.d_head = d_model // n_heads
        assert self.d_head % 4 == 0
        self.b4 = self.d_head // 4
        self.n_vault = n_vault_heads
        self.n_na = self.n_kv_heads - n_vault_heads
        assert self.n_na > 0
        self.covariant_v = covariant_v
        self.step_map = step_map
        self.max_angle = max_angle
        self.half_angle = half_angle

        self.q_dim = n_heads * self.d_head
        self.kv_dim = self.n_kv_heads * self.d_head
        self.qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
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

    def _split_qkv(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x_norm.shape
        proj = self.qkv(x_norm)
        q_f, k_f, v_f = proj.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q_f.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        k = k_f.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()
        v = v_f.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()
        return q, k, v

    def forward(
        self,
        x_norm: torch.Tensor,
        x_gauge: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x_norm.shape
        xg = x_norm if x_gauge is None else x_gauge
        q, k, v = self._split_qkv(x_norm)

        omega = self._compute_omega(xg)
        self._last_omega = {"na": omega.detach()}
        g = self._scan_holonomy(omega)

        nv = self.n_vault
        G = self.gqa_groups
        nv_q = nv * G
        if G == 1:
            q_na, k_na = fast_quat_act_so3_pair(g, q[:, nv:], k[:, nv:], conj=True)
            g_q = g
        else:
            g_q = g.repeat_interleave(G, dim=1)
            q_na = fast_quat_act_so3(g_q, q[:, nv_q:], conj=True)
            k_na = fast_quat_act_so3(g, k[:, nv:], conj=True)
        v_na = fast_quat_act_so3(g, v[:, nv:], conj=True) if self.covariant_v else v[:, nv:]

        if nv > 0:
            q_all = torch.cat([q[:, :nv_q], q_na], dim=1)
            k_all = torch.cat([k[:, :nv], k_na], dim=1)
            v_all = torch.cat([v[:, :nv], v_na], dim=1)
        else:
            q_all, k_all, v_all = q_na, k_na, v_na

        out_raw = F.scaled_dot_product_attention(q_all, k_all, v_all, is_causal=True, enable_gqa=(G > 1))
        if self.covariant_v:
            out_na = fast_quat_act_so3(g_q, out_raw[:, nv_q:], conj=False)
            out = torch.cat([out_raw[:, :nv_q], out_na], dim=1) if nv > 0 else out_na
        else:
            out = out_raw

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))

    def allocate_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> GaugeRoPECache:
        k_cache = torch.empty((batch_size, self.n_kv_heads, max_len, self.d_head), device=device, dtype=dtype)
        v_cache = torch.empty((batch_size, self.n_kv_heads, max_len, self.d_head), device=device, dtype=dtype)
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
        q, k, v = self._split_qkv(x_norm_1)

        omega = self._compute_omega(xg).float()
        u = quat_exp(omega, half_angle=self.half_angle) if self.step_map == "exp" else quat_cayley2(omega)
        g_new = quat_normalize(quat_mul(u, cache.g_last))

        nv = self.n_vault
        G = self.gqa_groups
        nv_q = nv * G
        if G == 1:
            q_na, k_na = fast_quat_act_so3_pair(g_new, q[:, nv:], k[:, nv:], conj=True)
            g_q = g_new
        else:
            g_q = g_new.repeat_interleave(G, dim=1)
            q_na = fast_quat_act_so3(g_q, q[:, nv_q:], conj=True)
            k_na = fast_quat_act_so3(g_new, k[:, nv:], conj=True)
        v_na = fast_quat_act_so3(g_new, v[:, nv:], conj=True) if self.covariant_v else v[:, nv:]

        if nv > 0:
            q_all = torch.cat([q[:, :nv_q], q_na], dim=1)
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
        out_raw = F.scaled_dot_product_attention(q_all, k_valid, v_valid, is_causal=False, enable_gqa=(G > 1))
        if self.covariant_v:
            out_na = fast_quat_act_so3(g_q, out_raw[:, nv_q:], conj=False)
            out = torch.cat([out_raw[:, :nv_q], out_na], dim=1) if nv > 0 else out_na
        else:
            out = out_raw

        return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D)), cache

    def step_decode_static(
        self,
        x_norm_1: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        g_last: torch.Tensor,
        write_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """CUDAGraph-friendly fixed-shape `T = 1` decode updating `k_buf/v_buf` at `write_idx` in-place."""
        B, T, D = x_norm_1.shape
        assert T == 1
        q, k, v = self._split_qkv(x_norm_1)
        omega = self._compute_omega(x_norm_1).float()
        u = quat_exp(omega, half_angle=self.half_angle) if self.step_map == "exp" else quat_cayley2(omega)
        g_new = quat_normalize(quat_mul(u, g_last))

        nv = self.n_vault
        G = self.gqa_groups
        nv_q = nv * G
        if G == 1:
            q_na, k_na = fast_quat_act_so3_pair(g_new, q[:, nv:], k[:, nv:], conj=True)
            g_q = g_new
        else:
            g_q = g_new.repeat_interleave(G, dim=1)
            q_na = fast_quat_act_so3(g_q, q[:, nv_q:], conj=True)
            k_na = fast_quat_act_so3(g_new, k[:, nv:], conj=True)
        v_na = fast_quat_act_so3(g_new, v[:, nv:], conj=True) if self.covariant_v else v[:, nv:]

        if nv > 0:
            q_all = torch.cat([q[:, :nv_q], q_na], dim=1)
            k_all = torch.cat([k[:, :nv], k_na], dim=1)
            v_all = torch.cat([v[:, :nv], v_na], dim=1)
        else:
            q_all, k_all, v_all = q_na, k_na, v_na

        k_buf[:, :, write_idx : write_idx + 1, :].copy_(k_all)
        v_buf[:, :, write_idx : write_idx + 1, :].copy_(v_all)
        out_raw = F.scaled_dot_product_attention(q_all, k_buf, v_buf, is_causal=False, enable_gqa=(G > 1))
        if self.covariant_v:
            out_na = fast_quat_act_so3(g_q, out_raw[:, nv_q:], conj=False)
            out = torch.cat([out_raw[:, :nv_q], out_na], dim=1) if nv > 0 else out_na
        else:
            out = out_raw
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D)), g_new


class StandardRoPELayer(nn.Module):
    """Standard 1D RoPE Attention (MHA or GQA) for apples-to-apples `T = 1` decode benchmarking."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_kv_heads = n_heads if n_kv_heads is None else int(n_kv_heads)
        assert d_model % n_heads == 0 and n_heads % self.n_kv_heads == 0
        self.gqa_groups = n_heads // self.n_kv_heads
        self.d_head = d_model // n_heads
        self.q_dim = n_heads * self.d_head
        self.kv_dim = self.n_kv_heads * self.d_head
        self.qkv = nn.Linear(d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.d_head, 2, dtype=torch.float32) / float(self.d_head)))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply(self, fn):
        super()._apply(fn)
        self.inv_freq = self.inv_freq.float()
        return self

    @staticmethod
    def _rot(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        x0, x1 = xf[..., 0::2], xf[..., 1::2]
        return torch.stack([x0 * cos - x1 * sin, x0 * sin + x1 * cos], dim=-1).flatten(-2).to(x.dtype)

    def _split_qkv(self, x_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x_norm.shape
        q_f, k_f, v_f = self.qkv(x_norm).split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1)
        q = q_f.view(B, T, self.n_heads, self.d_head).transpose(1, 2).contiguous()
        k = k_f.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()
        v = v_f.view(B, T, self.n_kv_heads, self.d_head).transpose(1, 2).contiguous()
        return q, k, v

    def allocate_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> GaugeRoPECache:
        k_cache = torch.empty((batch_size, self.n_kv_heads, max_len, self.d_head), device=device, dtype=dtype)
        v_cache = torch.empty((batch_size, self.n_kv_heads, max_len, self.d_head), device=device, dtype=dtype)
        g_dummy = torch.zeros((1,), device=device, dtype=torch.float32)
        return GaugeRoPECache(k_cache=k_cache, v_cache=v_cache, g_last=g_dummy, length=0)

    def step_decode_static(
        self,
        x_norm_1: torch.Tensor,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        write_idx: int,
    ) -> torch.Tensor:
        B, T, D = x_norm_1.shape
        assert T == 1
        q, k, v = self._split_qkv(x_norm_1)
        ang = float(write_idx) * self.inv_freq.view(1, 1, 1, -1)
        cos, sin = torch.cos(ang), torch.sin(ang)
        q_r = self._rot(q, cos, sin)
        k_r = self._rot(k, cos, sin)
        k_buf[:, :, write_idx : write_idx + 1, :].copy_(k_r)
        v_buf[:, :, write_idx : write_idx + 1, :].copy_(v)
        out = F.scaled_dot_product_attention(q_r, k_buf, v_buf, is_causal=False, enable_gqa=(self.gqa_groups > 1))
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, 1, D))
