# Non-Abelian Gauge Sequence Models (`gauge-sequence-models`)

**Unified Flagship Repository — Unit A (`Gauge-RoPE` + `Gauge-GDN`)**  
**Author:** Peter Wei (`peterwei.org`)  
**Paper:** [`paper/gauge_sequence_models.pdf`](paper/gauge_sequence_models.pdf) ([LaTeX source](paper/main.tex)) · **Pre-Registration:** [`PREREG_UNIFIED_V1.md`](PREREG_UNIFIED_V1.md) · **Provenance:** [`PROVENANCE.md`](PROVENANCE.md)  
**Companion Abelian Repos:** Unit B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) (`v2.1.3`, 2D+T video event-clock & physical KV eviction) · [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.6.13`, 1D event-clock RoPE)

This repository unifies our two non-Abelian $SO(3)\oplus 1$ sequence-memory architectures under **one moving-frame conjugation**, **one fused 3-level Triton quaternion engine**, and **one 11-page flagship manuscript**:

1. **`Gauge-RoPE` ($O(T)$ Softmax Memory inside 100% Unmodified FlashAttention / SDPA):** Exact relative non-Abelian parallel transport $\langle T_{G_t^*} q_t, T_{G_s^*} k_s \rangle = \langle q_t, T_{G_t G_s^*} k_s \rangle$ with toggleable covariant Value transport $y_t = T_{G_t}\sum_{s\le t}\alpha_{ts} T_{G_s^*} v_s$ and strictly write-once KV caches.
2. **`Gauge-GDN` ($O(1)$ Linear Associative Memory inside 100% Unmodified FLA `chunk_gated_delta_rule`):** Exact two-sided moving-frame conjugation $\widetilde{M}_t = T_{(G_t^{(V)})^*} M_t T_{G_t^{(K)}}$ reducing left/right covariant Gated DeltaNet identically to 100% unmodified `flash-linear-attention` (`4.77e-15` `fp64` error, `0.999984` `bf16` cosine, `0.81–0.87×` stock FLA flat to `64k`).

---

## Verified Closing H100 Results (`v1.1.3`, `PREREG_UNIFIED_V1.md`)

### 1. Strictly Symmetric 3-Seed Real 360° Panoramas + Seed-0 `Mamba-2/SSD` & Gate-Only Pre-Norm Controls
Re-confirmed all `8` arms (`13.06M–13.10M` params, `0.376%` spread) across `3` seeds on `40` strictly unseen CC0 Poly Haven panoramas under `SymmetricPanoramaWorldModel(input_mode="symmetric_residual")` (**zero `x_embed` skip bypass**, half-angle `quat_exp` `< 2.5 rad < π`; [`results/u1_g1_symmetric_panorama_h100.json`](results/u1_g1_symmetric_panorama_h100.json)), plus Seed-0 `Mamba-2/SSD` core ([`results/u1_g1_controls_s0_h100.json`](results/u1_g1_controls_s0_h100.json)) and zero-extra-parameter gate-only pre-norm controls ([`results/u1_v111_surgical_closure_h100.json`](results/u1_v111_surgical_closure_h100.json)):

| Arm (`13.06M–13.10M`, 3 seeds) | State | `ID_L16` | `OOD_L128` | `OOD_L256` | `Comm64` | `Loop128` | `I2b` Drop (`L128 / Loop`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *`AE_ORACLE` / `MEAN_PREFIX`* | — | *25.97 / 14.81* | *26.00 / 14.49* | *25.97 / 14.62* | *25.72 / 14.71* | *26.12 / 14.97* | — |
| `sliding_window_softmax` | `O(W)` | `15.24 ± .02` | `14.25 ± .13` | `14.14 ± .23` | `14.85 ± .04` | `14.05 ± .23` | — |
| `gdn_pure` (stock FLA) | `O(1)` | `18.11 ± .15` | `15.16 ± .06` | `15.00 ± .02` | `16.30 ± .20` | `14.74 ± .06` | — |
| `deltaproduct2_pure` | `O(1)` | `18.43 ± .19` | `15.21 ± .01` | `15.04 ± .04` | `16.47 ± .35` | `14.63 ± .22` | — |
| `sfda_abelian_qk` ($SO(2)$) | `O(1)` | `17.10 ± .42` | `14.93 ± .10` | `14.77 ± .05` | `15.83 ± .26` | `14.56 ± .15` | — |
| `gauge_gdn_qk_exp` | `O(1)` | `19.33 ± .01` | `16.86 ± .20` | `16.17 ± .37` | `18.27 ± .13` | `15.72 ± .60` | `-2.78 / -1.53*` |
| **`gauge_gdn_rolesplit_exp`** | **`O(1)`** | `19.67 ± .10` | `18.47 ± .15` | **`17.86 ± .30`** | **`19.19 ± .15`** | **`17.93 ± .31`** | **`-4.80 / -3.90`** |
| **`gauge_gdn_v_exp`** | **`O(1)`** | **`19.80 ± .07`** | **`18.52 ± .08`** | `17.70 ± .42` | `19.18 ± .03` | `17.84 ± .27` | **`-4.62 / -3.50`** |
| `gauge_rope_exp` *(ceiling)* | `O(T)` | `20.95 ± .18` | `19.71 ± .11` | `19.32 ± .11` | `20.51 ± .19` | `19.09 ± .20` | `-6.07 / -5.37` |

- **Co-winning `O(1)` steerable hologram:** `V-only` and `Role-Split` tie statistically (`+0.05 [-0.31, +0.40]` `OOD128`, `-0.10 [-0.90, +0.71]` `Loop128`), beating `gdn_pure` by **`+3.36 dB` `[+3.05, +3.67]`** (`OOD128`) and **`+3.10 dB` `[+2.34, +3.86]`** (`Loop128`), beating `SFDA` by **`+3.59 / +3.28 dB`**, and beating `QK-only` across all 4 OOD splits (**`+1.66 dB` `[+1.36, +1.97]`** `OOD128`, **`+2.12 dB` `[+1.18, +3.06]`** `Loop128`). (`*`Note: `QK-only` `I2b` CI on `Loop128` is `[-3.45, +0.39]`, whereas `V-only` and `Role-Split` stay strictly negative on `3/3` seeds.)
- **Seed-0 controls (`results/u1_g1_controls_s0_h100.json`, `results/u1_v111_surgical_closure_h100.json`):** `mamba2_pure` (SSD scalar-decay core, `15.09 / 14.49 dB`), zero-extra-parameter gate-only pre-norm controls `gdn_pure_gate_prenorm` (`14.81 / 14.34 dB`, `d_ff=1360`) and `deltaproduct2_pure_gate_prenorm` (`15.18 / 14.61 dB`, `d_ff=1008`, completely finite with zero instability), and `x_embed` skip controls (`-0.19` to `+0.06 dB` for `gdn_pure`).

### 2. Live H100 Fused Q+K Triton, True $SO(3)$ `64k` State Drift, & Captured `CUDAGraph` `T=1` Decode Frontier (`v1.1.3`)
[`results/u1_g2_v2_gqa_cudagraph_h100.json`](results/u1_g2_v2_gqa_cudagraph_h100.json) & [`results/u1_v111_surgical_closure_h100.json`](results/u1_v111_surgical_closure_h100.json) (`d=2048, H_q=16, D_h=128, bf16`, production **`fp32`** recurrent state $\widetilde{M}$, `16:4` GQA `Standard RoPE` & `Gauge-RoPE` + `16:16` MHA):
- **Single-Launch Fused Q+K Triton Parity & Speed:** `g_max_err = 1.27e-6`, `yq/yk_max_err = 7.85e-6 / 7.52e-6`, `dw/dq/dk_rel_err = 1.01e-6 / 7.71e-7 / 7.73e-7`; **`0.1971 ms` vs. `0.2314 ms` (`1.174×` faster)** than two separate launches.
- **True Non-Commuting $SO(3)$ `64k` State Drift vs. `fp64`:** Executing `65,536` cumulative $G_t = \mathrm{norm}(\exp(\boldsymbol{\omega}_t/2)\otimes G_{t-1})$ holonomy updates, covariant frame conjugations, delta updates, and un-rotations holds `fp32` holonomy drift `1.30e-5` (unit-norm err `8.13e-8`) and production **`fp32` state** `y_cos = 1.00000000`, `y_rel_l2 = 6.57e-7`, `M_rel_l2 = 1.27e-5` (vs. `bf16` state `y_cos = 0.999876`, `y_rel_l2 = 1.58e-2`); slow-$\alpha \in [0.998, 1.0]$ stress holds `fp32` `y_cos = 1.00000000` (`y_rel_l2 = 6.46e-7`). Live H100 `CUDAGraph` in-place `.copy_()` holonomy state advancement verified for both `v_only` and `rolesplit`.
- **Captured `CUDAGraph` `T=1` Decode Crossover:**
  - `B=1, T=64k`: `Gauge-GDN (V-only, fp32)` (`0.171 ms`, `0.024 GB`) edges `Gauge-RoPE 16:4 GQA` (`0.173 ms`, `3.000 GB`, `125×`) and `MHA` (`0.310 ms`, `12.000 GB`, `500×`).
  - `B=16, T=16k`: `Gauge-GDN (V-only)` (`0.233 ms`) already beats `Standard RoPE 16:4 GQA` (`0.239 ms`), `Gauge-RoPE GQA` (`0.334 ms`), and `MHA` (`0.853 ms`).
  - `B=32, T=64k`: `Gauge-GDN (V-only)` hits **`0.313 ms/tok`** (`102.4k tok/s` 1L) = **`4.57×` faster** than `Standard RoPE 16:4 GQA` (`1.428 ms`), **`4.86×`** vs. `Gauge-RoPE GQA` (`1.520 ms`), and **`18.19×`** vs. `MHA` (`5.684 ms`)—adding **`+49%` single-layer step latency over plain `fp32` `GDN` (`0.210 ms`)**—with **`127×` smaller projected 24-layer state vs. GQA** (`0.756 GB` vs. `96.00 GB`) and **`508×` vs. MHA** (`384.00 GB`). `Role-Split` runs `0.428 ms` (`3.33× / 3.55× / 13.28×`).

---

## Repository Layout & Quickstart

- `gauge_seq/quat_ops.py` — Exact $SU(2)/SO(3)$ algebra, `quat_exp` (`half_angle=True`), `quat_cayley2`, `quat_cayley2x2`, `O(log T)` scan + exact `O(T)` Lie VJP.
- `gauge_seq/triton_quat.py` — Fused Triton `BLOCK_T=128` 3-level `half_angle` `quat_exp` scan + VJP + 18-FLOP Rodrigues kernels (with exact PyTorch CPU/`fp64` fallback).
- `gauge_seq/softmax_gauge.py` — `O(T)` `GaugeRoPELayer` with parallel SDPA + exact `T=1` cached KV decode.
- `gauge_seq/linear_gauge.py` — `O(1)` `GaugeGDNLayer` wrapping unmodified FLA `chunk_gated_delta_rule` + exact `T=1` recurrent matrix-state decode.
- `gauge_seq/panorama_symmetric.py` — Strictly symmetric 360° panorama world model (`symmetric_residual` and `symmetric_skip` modes, zero `x_embed` bypass, `0.0` blind-rollout GT leak).
- `scripts/modal_closing_unit_a.py` — Pre-registered Modal H100 runner (`--exp decode` and `--exp panorama --seeds 0,1,2`).
- `paper/main.tex` & `paper/gauge_sequence_models.pdf` — 11-page unified flagship manuscript.

```bash
PYTHONPATH=. pytest -q tests/          # 38/38 unit tests passing
PYTHONPATH=. python3 scripts/quickstart.py
```
