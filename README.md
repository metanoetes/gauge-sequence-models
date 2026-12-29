# Non-Abelian Gauge Sequence Models (`gauge-seq`)

**Unified Research Repository — Unit A (`Gauge-RoPE` + `Gauge-GDN`)**  
**Author:** Peter Wei (`peterwei.org`)

This repository consolidates our two non-Abelian $SO(3)\oplus 1$ sequence-memory architectures into one bug-fixed codebase, one shared quaternion/Triton engine, and one cohesive manuscript:

1. **`Gauge-RoPE` ($O(T)$ Softmax Memory inside Unmodified FlashAttention / SDPA):** Exact relative non-Abelian parallel transport $\langle T_{G_t^*} q_t, T_{G_s^*} k_s \rangle = \langle q_t, T_{G_t G_s^*} k_s \rangle$ with toggleable covariant Value transport $y_t = T_{G_t}\sum_{s\le t}\alpha_{ts} T_{G_s^*} v_s$ and strictly write-once KV caches.
2. **`Gauge-GDN` ($O(1)$ Linear Associative Memory inside Unmodified FLA `chunk_gated_delta_rule`):** Exact two-sided moving-frame conjugation $\widetilde{M}_t = T_{(G_t^{(V)})^*} M_t T_{G_t^{(K)}}$ reducing left/right covariant Gated DeltaNet identically to 100% unmodified `flash-linear-attention` (`< 1e-14` `fp64` error, `0.81–0.87×` stock FLA through `64k`).

## Why Unified?

- **One shared, mathematically verified Lie core (`gauge_seq/quat_ops.py` & `gauge_seq/triton_quat.py`):** Fixes the factor-of-2 `quat_exp` convention cleanly (`half_angle=True` default so adjoint $SO(3)$ rotation angle equals $\|\boldsymbol{\omega}\|$, capping `< 2.5 rad < π` under `smooth_norm_clamp`), verifies exact finite $180^\circ$ norms for `quat_cayley2` (`‖ω‖ = 2`, slope `0.500`) and `quat_cayley2x2` (`‖ω₁‖ = ‖ω₂‖ = 2(√2−1) ≈ 0.8284`, slope `0.854`), and implements the exact left-accumulated $\mathfrak{su}(2)$ VJP backward $S_t = \sum_{s\ge t}\mathrm{Im}(G_s^* \otimes \bar{G}_s)$.
- **One end-to-end $O(T)$ vs. $O(1)$ Pareto story:** Combines `Gauge-RoPE`'s causal representation-vs-readout dissociation on $A_5$ and $A_5+\text{MQAR}$ with `Gauge-GDN`'s `Alpha-Collapse Lockout`, single-model $A_5 \cup S_5$ double dissociation, and real-pixel 360° panorama world modeling (fixing Phase 1's `x_embed` skip asymmetry and adding `T=1` stateful decode latency & KV/state VRAM benchmarks at `4k–64k`).
- **One honest, reconciled `124M` language boundary:** Replaces conflicting single-repo `124M` LM claims with a single concise symmetry-matching boundary (including `2V+10Ab` and unclamped `SO(2)-GDN`).

## Layout

- `gauge_seq/quat_ops.py` — Exact $SU(2)/SO(3)$ algebra, `quat_exp` (`half_angle=True`), `quat_cayley2`, `quat_cayley2x2`, `O(log T)` scan + exact `O(T)` Lie VJP.
- `gauge_seq/triton_quat.py` — Fused Triton `BLOCK_T=128` 3-level `quat_exp` scan + VJP + 18-FLOP Rodrigues kernels (with exact PyTorch CPU/`fp64` fallback).
- `gauge_seq/softmax_gauge.py` — `O(T)` `GaugeRoPELayer` with parallel SDPA + exact `T=1` cached KV decode.
- `gauge_seq/linear_gauge.py` — `O(1)` `GaugeGDNLayer` wrapping unmodified FLA `chunk_gated_delta_rule` + exact `T=1` recurrent matrix-state decode.
- `gauge_seq/panorama_symmetric.py` — Strictly symmetric 360° panorama world model (`symmetric_residual` and `symmetric_skip` modes, zero input-skip asymmetry, `d_ff % 16 == 0` parity).
- `scripts/modal_closing_unit_a.py` — Pre-registered Modal H100 runner for the 2 closing experiments in [`PREREG_UNIFIED_V1.md`](PREREG_UNIFIED_V1.md).
- `scripts/quickstart.py` — 5-second CPU verification of Propositions 1 & 2, `T=1` decode parity, and panorama input symmetry.
- `paper/main.tex` — Unified flagship manuscript draft.
- [`PROVENANCE.md`](PROVENANCE.md) — Immutable commit SHAs, release tags, and `PREREG_*.md` SHA-256 hashes from predecessor repos (`gauge-rope` `v1.6.2`, `gauge-gdn` `v1.0.1`).

## Quickstart

```bash
PYTHONPATH=. pytest -q tests/
PYTHONPATH=. python3 scripts/quickstart.py
```
