"""Strictly Symmetric 360° Panorama World Model (`SymmetricPanoramaWorldModel`).

Closes the Phase-1 `x_embed` skip asymmetry disclosed in `gauge-gdn v1.0.1`:
- `input_mode = "symmetric_residual"` (DEFAULT): NO layer-0 `x_embed` skip connection anywhere.
  Every block `L0..L3` receives ONLY its own residual stream `x`. Continuous-scale projectors
  read pre-norm `x` symmetrically across layers (never bypassing intermediate layers with raw `x_embed`).
- `input_mode = "symmetric_skip"`: EVERY arm (including `gdn_pure`, `deltaproduct2_pure`, and
  `sliding_window_softmax`) receives the exact same residual `x_embed` addition into every block,
  eliminating any privileged input path for gauge/phase arms.
- Uses `half_angle = True` (`SO(3)` rotation angle == `||omega||`, `max_angle = 2.5 < pi`).
- Strictly parameter-matched (`d_ff % 16 == 0`, `<= 1%` spread across all 8 arms).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .linear_gauge import GaugeGDNLayer, run_deltaproduct2_fla
from .softmax_gauge import GaugeRoPELayer


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class SlidingWindowSoftmaxLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window_size: int = 24) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window_size = window_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        del x_gauge, use_fla
        B, T, D = x_norm.shape
        q, k, v = self.qkv(x_norm).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        idx = torch.arange(T, device=x_norm.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        mask = (diff >= 0) & (diff < self.window_size)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class DeltaProduct2Layer(nn.Module):
    """Parameter-matched 2-reflection DeltaProduct(2) running on unmodified 2x-interleaved FLA."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.kv2 = nn.Linear(d_model, 2 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.beta_proj = nn.Linear(d_model, 2 * n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.5)
        nn.init.constant_(self.beta_proj.bias, 0.0)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        del x_gauge
        B, T, D = x_norm.shape
        q, k1, v1 = self.qkv(x_norm).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        k2, v2 = self.kv2(x_norm).view(B, T, 2, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1), p=2.0, dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2), p=2.0, dim=-1, eps=1e-6)
        v1, v2 = F.silu(v1), F.silu(v2)
        log_alpha = -F.softplus(-self.alpha_proj(x_norm).transpose(1, 2).float())
        betas = 2.0 * torch.sigmoid(self.beta_proj(x_norm).view(B, T, 2, self.n_heads).permute(2, 0, 3, 1).float())
        out = run_deltaproduct2_fla(q, k1, v1, betas[0], k2, v2, betas[1], log_alpha, use_fla=use_fla)
        return self.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class Mamba2SSDLayer(nn.Module):
    """Parameter-matched scalar-decay Mamba-2 / SSD linear recurrence (`M_t = alpha_t M_{t-1} + v_t k_t^T`).

    Runs via unmodified `fla.ops.simple_gla.chunk_simple_gla` on CUDA when installed, with exact
    PyTorch fallback (identical O(1) matrix state, scalar decay, zero Householder delta overwrite).
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.alpha_proj = nn.Linear(d_model, n_heads, bias=True)
        self.dt_proj = nn.Linear(d_model, n_heads, bias=True)
        nn.init.constant_(self.alpha_proj.bias, 2.5)
        nn.init.constant_(self.dt_proj.bias, -1.5)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        del x_gauge
        B, T, D = x_norm.shape
        q, k, v = self.qkv(x_norm).view(B, T, 3, self.n_heads, self.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k), p=2.0, dim=-1, eps=1e-6)
        v = F.silu(v)
        log_alpha = -F.softplus(-self.alpha_proj(x_norm).transpose(1, 2).float())
        dt = F.softplus(self.dt_proj(x_norm).transpose(1, 2).float()).unsqueeze(-1).to(v.dtype)
        v_scaled = v * dt
        if use_fla and q.is_cuda:
            try:
                from fla.ops.simple_gla import chunk_simple_gla

                y, _ = chunk_simple_gla(
                    q=q.transpose(1, 2).contiguous(),
                    k=k.transpose(1, 2).contiguous(),
                    v=v_scaled.transpose(1, 2).contiguous(),
                    g=log_alpha.transpose(1, 2).contiguous(),
                    scale=1.0,
                )
                return self.o_proj(y.contiguous().view(B, T, D))
            except Exception:
                pass
        # Exact parallel SSD fallback: Y = (L * (Q K^T)) V where L_{ts} = exp(cs_t - cs_s) for t >= s
        cs = torch.cumsum(log_alpha, dim=-1)  # (B, H, T)
        diff = cs.unsqueeze(-1) - cs.unsqueeze(-2)  # (B, H, T, T)
        causal = torch.tril(torch.ones((T, T), device=q.device, dtype=torch.bool))
        decay = torch.where(causal, torch.exp(diff.clamp(max=0.0)), torch.zeros_like(diff))
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * decay
        y = torch.matmul(scores, v_scaled.float()).to(q.dtype)
        return self.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))


class PreNormInputGDNLayer(nn.Module):
    """Reviewer control: stock `gdn_pure` given explicit pre-norm residual `x_in` into gates & QKV bias."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.base = GaugeGDNLayer(d_model, n_heads, mode="plain")
        self.prenorm_scale = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.prenorm_scale.weight, std=0.02)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        xg = x_norm if x_gauge is None else x_gauge
        # Inject pre-norm residual features directly alongside RMSNorm output so ||d_omega|| is never warped
        x_aug = x_norm + self.prenorm_scale(xg)
        return self.base(x_aug, x_gauge=xg, use_fla=use_fla)


class PreNormInputDeltaProduct2Layer(nn.Module):
    """Legacy v1.1.0 control: stock `deltaproduct2_pure` given explicit pre-norm residual `x_in` alongside `x_norm`."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.base = DeltaProduct2Layer(d_model, n_heads)
        self.prenorm_scale = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.prenorm_scale.weight, std=0.02)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        xg = x_norm if x_gauge is None else x_gauge
        x_aug = x_norm + self.prenorm_scale(xg)
        return self.base(x_aug, x_gauge=xg, use_fla=use_fla)


class GatePreNormGDNLayer(nn.Module):
    """Exact gate-only pre-norm control: `q,k,v` read post-RMSNorm `x_norm`; ONLY bounded `alpha,beta` gates read pre-norm `x_in`.

    Zero extra parameters (identical `d_ff = 1360` to `gdn_pure`) and bounded gate outputs prevent the
    unbounded QKV pre-norm blowup observed in `PreNormInputDeltaProduct2Layer`.
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.base = GaugeGDNLayer(d_model, n_heads, mode="plain")

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        from .linear_gauge import run_unmodified_gdn

        B, T, D = x_norm.shape
        xg = x_norm if x_gauge is None else x_gauge
        q, k, v = self.base.qkv(x_norm).view(B, T, 3, self.base.n_heads, self.base.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k = F.normalize(F.silu(k), p=2.0, dim=-1, eps=1e-6)
        v = F.silu(v)
        log_alpha, beta = self.base._compute_gates(xg)
        y = run_unmodified_gdn(q, k, v, log_alpha, beta, use_fla=use_fla)
        return self.base.o_proj(y.transpose(1, 2).contiguous().view(B, T, D))


class GatePreNormDeltaProduct2Layer(nn.Module):
    """Exact gate-only pre-norm control for `DeltaProduct(2)`: `q,k,v` read `x_norm`; ONLY bounded `alpha,beta` read pre-norm `x_in`.

    Zero extra parameters (identical `d_ff` to `deltaproduct2_pure`).
    """

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.base = DeltaProduct2Layer(d_model, n_heads)

    def forward(self, x_norm: torch.Tensor, x_gauge: Optional[torch.Tensor] = None, use_fla: bool = True) -> torch.Tensor:
        B, T, D = x_norm.shape
        xg = x_norm if x_gauge is None else x_gauge
        q, k1, v1 = self.base.qkv(x_norm).view(B, T, 3, self.base.n_heads, self.base.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        k2, v2 = self.base.kv2(x_norm).view(B, T, 2, self.base.n_heads, self.base.d_head).permute(2, 0, 3, 1, 4).unbind(dim=0)
        q = F.normalize(F.silu(q), p=2.0, dim=-1, eps=1e-6)
        k1 = F.normalize(F.silu(k1), p=2.0, dim=-1, eps=1e-6)
        k2 = F.normalize(F.silu(k2), p=2.0, dim=-1, eps=1e-6)
        v1, v2 = F.silu(v1), F.silu(v2)
        log_alpha = -F.softplus(-self.base.alpha_proj(xg).transpose(1, 2).float())
        betas = 2.0 * torch.sigmoid(self.base.beta_proj(xg).view(B, T, 2, self.base.n_heads).permute(2, 0, 3, 1).float())
        out = run_deltaproduct2_fla(q, k1, v1, betas[0], k2, v2, betas[1], log_alpha, use_fla=use_fla)
        return self.base.o_proj(out.transpose(1, 2).contiguous().view(B, T, D))


def _build_mixer(arm: str, d_model: int, n_heads: int, window_size: int = 24) -> nn.Module:
    if arm == "sliding_window_softmax":
        return SlidingWindowSoftmaxLayer(d_model, n_heads, window_size=window_size)
    if arm == "gdn_pure":
        return GaugeGDNLayer(d_model, n_heads, mode="plain")
    if arm == "deltaproduct2_pure":
        return DeltaProduct2Layer(d_model, n_heads)
    if arm == "mamba2_pure":
        return Mamba2SSDLayer(d_model, n_heads)
    if arm == "gdn_pure_prenorm":
        return PreNormInputGDNLayer(d_model, n_heads)
    if arm == "deltaproduct2_pure_prenorm":
        return PreNormInputDeltaProduct2Layer(d_model, n_heads)
    if arm == "gdn_pure_gate_prenorm":
        return GatePreNormGDNLayer(d_model, n_heads)
    if arm == "deltaproduct2_pure_gate_prenorm":
        return GatePreNormDeltaProduct2Layer(d_model, n_heads)
    if arm == "sfda_abelian_qk":
        return GaugeGDNLayer(d_model, n_heads, mode="so2_qk")
    if arm == "so2_gdn_v_graded":
        return GaugeGDNLayer(d_model, n_heads, mode="so2_v_graded")
    if arm == "so2_gdn_v_full":
        return GaugeGDNLayer(d_model, n_heads, mode="so2_v_full")
    if arm == "gauge_gdn_qk_exp":
        return GaugeGDNLayer(d_model, n_heads, mode="qk_only", step_map="exp", max_angle=2.5, half_angle=True)
    if arm == "gauge_gdn_v_exp":
        return GaugeGDNLayer(d_model, n_heads, mode="v_only", step_map="exp", max_angle=2.5, half_angle=True)
    if arm == "gauge_gdn_rolesplit_exp":
        return GaugeGDNLayer(d_model, n_heads, mode="rolesplit", step_map="exp", max_angle=2.5, half_angle=True)
    if arm == "gauge_rope_exp":
        return GaugeRoPELayer(d_model, n_heads, n_vault_heads=max(1, n_heads // 4), covariant_v=True, step_map="exp", max_angle=2.5, half_angle=True)
    raise ValueError(f"Unknown panorama arm: {arm}")


class SymmetricPanoramaBlock(nn.Module):
    """Strictly input-symmetric Transformer/Linear block with zero arm-privileged bypasses."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arm: str,
        input_mode: str = "symmetric_residual",
        window_size: int = 24,
    ) -> None:
        super().__init__()
        if input_mode not in ("symmetric_residual", "symmetric_skip"):
            raise ValueError(f"Unknown input_mode: {input_mode}")
        self.arm = arm
        self.input_mode = input_mode
        self.norm1 = RMSNorm(d_model)
        self.mixer = _build_mixer(arm, d_model, n_heads, window_size=window_size)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)
        if input_mode == "symmetric_skip":
            # Symmetric across ALL arms (GDN, DeltaProduct2, SFDA, Gauge-GDN, Gauge-RoPE)
            self.embed_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        x_embed: Optional[torch.Tensor] = None,
        use_fla: bool = True,
    ) -> torch.Tensor:
        if self.input_mode == "symmetric_skip":
            assert x_embed is not None
            x_in = x + self.embed_gate * x_embed
        else:
            # Strictly residual stream only — x_embed is IGNORED in L0..L3
            x_in = x

        x_norm = self.norm1(x_in)
        # Pre-norm residual `x_in` is passed symmetrically as `x_gauge` (no layer-0 bypass!)
        if isinstance(self.mixer, GaugeRoPELayer):
            h = self.mixer(x_norm, x_gauge=x_in)
        else:
            h = self.mixer(x_norm, x_gauge=x_in, use_fla=use_fla)
        x = x + h
        x = x + self.mlp(self.norm2(x))
        return x


def compute_matched_dff_16(
    d_model: int,
    n_heads: int,
    arm: str,
    base_d_ff: int = 1360,
    ref_arm: str = "gdn_pure",
) -> int:
    assert base_d_ff % 16 == 0
    if arm == ref_arm:
        return base_d_ff
    p_ref = sum(p.numel() for p in _build_mixer(ref_arm, d_model, n_heads).parameters())
    p_arm = sum(p.numel() for p in _build_mixer(arm, d_model, n_heads).parameters())
    dff_exact = base_d_ff - (p_arm - p_ref) / float(3 * d_model)
    return max(64, int(round(dff_exact / 16.0) * 16))


class SymmetricPanoramaWorldModel(nn.Module):
    """Parameter-matched, strictly input-symmetric 360° Panorama World Model."""

    PHASE2_CONTROL_ARMS: Tuple[str, ...] = (
        "gdn_pure",
        "so2_gdn_v_graded",
        "so2_gdn_v_full",
        "gauge_gdn_v_exp",
        "gauge_gdn_rolesplit_exp",
    )

    ALL_ARMS: Tuple[str, ...] = (
        "sliding_window_softmax",
        "gdn_pure",
        "deltaproduct2_pure",
        "sfda_abelian_qk",
        "gauge_gdn_qk_exp",
        "gauge_gdn_v_exp",
        "gauge_gdn_rolesplit_exp",
        "gauge_rope_exp",
    )

    def __init__(
        self,
        arm: str,
        latent_dim: int = 512,
        d_model: int = 512,
        n_heads: int = 8,
        n_layers: int = 4,
        base_d_ff: int = 1360,
        input_mode: str = "symmetric_residual",
        window_size: int = 24,
    ) -> None:
        super().__init__()
        self.arm = arm
        self.input_mode = input_mode
        self.d_ff = compute_matched_dff_16(d_model, n_heads, arm, base_d_ff=base_d_ff)
        self.d_act = 16
        self.d_vis = d_model - self.d_act
        assert self.d_vis > 0 and self.d_vis % 16 == 0
        self.z_proj = nn.Linear(latent_dim, self.d_vis, bias=False)
        self.act_proj = nn.Linear(5, self.d_act, bias=False)
        self.blocks = nn.ModuleList(
            [
                SymmetricPanoramaBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=self.d_ff,
                    arm=arm,
                    input_mode=input_mode,
                    window_size=window_size,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.out_head = nn.Linear(d_model, latent_dim, bias=True)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def set_knockout(self, ko_mode: Optional[str], u1_per_layer: Optional[List[object]] = None) -> None:
        for i, blk in enumerate(self.blocks):
            if hasattr(blk.mixer, "ko_mode"):
                blk.mixer.ko_mode = ko_mode
                blk.mixer.ko_u1 = None if (u1_per_layer is None or i >= len(u1_per_layer)) else u1_per_layer[i]

    def build_param_groups(self, weight_decay: float = 1e-2) -> List[Dict[str, object]]:
        """Zero weight decay on Lie-algebra generators, norms, gates, and biases."""
        decay, no_decay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if (
                "omega_" in name
                or "theta_" in name
                or "norm" in name
                or "embed_gate" in name
                or name.endswith(".bias")
                or p.ndim < 2
            ):
                no_decay.append(p)
            else:
                decay.append(p)
        return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]

    def collect_last_omegas(self) -> List[Dict[str, torch.Tensor]]:
        out: List[Dict[str, torch.Tensor]] = []
        for blk in self.blocks:
            out.append(getattr(blk.mixer, "_last_omega", None) or {})
        return out

    def forward(
        self,
        z_obs: torch.Tensor,
        is_obs: torch.Tensor,
        d_omega: torch.Tensor,
        use_fla: bool = True,
    ) -> torch.Tensor:
        # Strictly zero out z_obs on blind rollout steps (is_obs == 0 -> ZERO GT leak!)
        is_obs_3d = is_obs.unsqueeze(-1) if is_obs.dim() == 2 else is_obs
        z_scaled = (z_obs * is_obs_3d) / math.sqrt(float(z_obs.shape[-1]))
        act_feats = torch.cat([is_obs_3d, 1.0 - is_obs_3d, d_omega], dim=-1)
        x_embed = torch.cat([self.z_proj(z_scaled), self.act_proj(act_feats)], dim=-1)
        x = x_embed
        for blk in self.blocks:
            x = blk(x, x_embed=x_embed if self.input_mode == "symmetric_skip" else None, use_fla=use_fla)
        return self.out_head(self.final_norm(x))
