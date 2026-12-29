# Non-Abelian Gauge Sequence Models (`gauge-sequence-models`)

**Unified Flagship Repository — Unit A (`Gauge-RoPE` + `Gauge-GDN`)**  
**Author:** Peter Wei (`peterwei.org`)  
**Paper:** [`paper/gauge_sequence_models.pdf`](paper/gauge_sequence_models.pdf) ([LaTeX source](paper/main.tex)) · **Pre-Registration:** [`PREREG_UNIFIED_V1.md`](PREREG_UNIFIED_V1.md) · **Provenance:** [`PROVENANCE.md`](PROVENANCE.md)  
**Companion Abelian Repos:** Unit B [`helical-mrope`](https://github.com/metanoetes/helical-mrope) (`v2.0.0`, 2D+T video event-clock & physical KV eviction) · [`state-gated-rope`](https://github.com/metanoetes/state-gated-rope) (`v0.6.9`, 1D event-clock RoPE)

This repository unifies our two non-Abelian $SO(3)\oplus 1$ sequence-memory architectures under **one moving-frame conjugation**, **one fused 3-level Triton quaternion engine**, and **one 10-page flagship manuscript**:

1. **`Gauge-RoPE` ($O(T)$ Softmax Memory inside 100% Unmodified FlashAttention / SDPA):** Exact relative non-Abelian parallel transport $\langle T_{G_t^*} q_t, T_{G_s^*} k_s \rangle = \langle q_t, T_{G_t G_s^*} k_s \rangle$ with toggleable covariant Value transport $y_t = T_{G_t}\sum_{s\le t}\alpha_{ts} T_{G_s^*} v_s$ and strictly write-once KV caches.
2. **`Gauge-GDN` ($O(1)$ Linear Associative Memory inside 100% Unmodified FLA `chunk_gated_delta_rule`):** Exact two-sided moving-frame conjugation $\widetilde{M}_t = T_{(G_t^{(V)})^*} M_t T_{G_t^{(K)}}$ reducing left/right covariant Gated DeltaNet identically to 100% unmodified `flash-linear-attention` (`4.77e-15` `fp64` error, `0.999984` `bf16` cosine, `0.81–0.87×` stock FLA flat to `64k`).

---

## Verified Closing H100 Results (`v1.0.0`, `PREREG_UNIFIED_V1.md`)

### 1. Strictly Symmetric 3-Seed Real 360° Panoramas (`U1-G1`, `$2.55` H100)
Re-confirmed all `8` arms (`13.1M` params, `0.376%` spread) across `3` seeds on `40` strictly unseen CC0 Poly Haven panoramas under `SymmetricPanoramaWorldModel(input_mode="symmetric_residual")` (**zero `x_embed` skip bypass**, half-angle `quat_exp` `< 2.5 rad < π`; [`results/u1_g1_symmetric_panorama_h100.json`](results/u1_g1_symmetric_panorama_h100.json)):

| Arm (`13.1M`, 3 seeds) | State | `ID_L16` | `OOD_L128` | `OOD_L256` | `Comm64` | `Loop128` | `I2b` Drop (`L128 / Loop`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| *`AE_ORACLE` / `MEAN_PREFIX`* | — | *25.97 / 14.81* | *26.00 / 14.49* | *25.97 / 14.62* | *25.72 / 14.71* | *26.12 / 14.97* | — |
| `sliding_window_softmax` | `O(W)` | `15.24 ± .02` | `14.25 ± .13` | `14.14 ± .23` | `14.85 ± .04` | `14.05 ± .23` | — |
| `gdn_pure` (stock FLA) | `O(1)` | `18.11 ± .15` | `15.16 ± .06` | `15.00 ± .02` | `16.30 ± .20` | `14.74 ± .06` | — |
| `deltaproduct2_pure` | `O(1)` | `18.43 ± .19` | `15.21 ± .01` | `15.04 ± .04` | `16.47 ± .35` | `14.63 ± .22` | — |
| `sfda_abelian_qk` ($SO(2)$) | `O(1)` | `17.10 ± .42` | `14.93 ± .10` | `14.77 ± .05` | `15.83 ± .26` | `14.56 ± .15` | — |
| `gauge_gdn_qk_exp` | `O(1)` | `19.33 ± .01` | `16.86 ± .20` | `16.17 ± .37` | `18.27 ± .13` | `15.72 ± .60` | `-2.78 / -1.53` |
| **`gauge_gdn_rolesplit_exp`** | **`O(1)`** | `19.67 ± .10` | `18.47 ± .15` | **`17.86 ± .30`** | **`19.19 ± .15`** | **`17.93 ± .31`** | **`-4.80 / -3.90`** |
| **`gauge_gdn_v_exp`** | **`O(1)`** | **`19.80 ± .07`** | **`18.52 ± .08`** | `17.70 ± .42` | `19.18 ± .03` | `17.84 ± .27` | **`-4.62 / -3.50`** |
| `gauge_rope_exp` *(ceiling)* | `O(T)` | `20.95 ± .18` | `19.71 ± .11` | `19.32 ± .11` | `20.51 ± .19` | `19.09 ± .20` | `-6.07 / -5.37` |

- **All paired `df=2` Student-$t$ 95% CIs strictly `> 0`:** `V-only` beats `gdn_pure` by **`+3.36 dB` `[+3.05, +3.67]`** (`OOD128`) and **`+3.10 dB` `[+2.34, +3.86]`** (`Loop128`), beats `SFDA` by **`+3.59 / +3.28 dB`**, and beats `QK-only` across all 4 OOD splits (**`+1.66 dB` `[+1.36, +1.97]`** `OOD128`, **`+2.12 dB` `[+1.18, +3.06]`** `Loop128`).
- **Seed-0 `symmetric_skip` control:** Giving `x_embed` skip explicitly to `gdn_pure` (`15.15 / 14.48 dB`, `-0.04 / -0.19 dB`) and `deltaproduct2_pure` (`15.20 / 14.41 dB`, `0.00 / -0.04 dB`) yields zero improvement.

### 2. Live H100 Half-Angle Triton Parity & `T=1` Stateful Decode Frontier (`U1-G2`, `$0.009` H100)
[`results/u1_g2_t1_decode_h100.json`](results/u1_g2_t1_decode_h100.json) (`d=2048, H=16, D_h=128, bf16`, 24-layer state projection):
- **Live H100 `half_angle=True` Triton vs. exact `fp64` (`T=512`):** `g_max_err = 1.27e-6`, `y_max_err = 7.85e-6`, `dw_rel_err = 9.41e-7`, `dx_rel_err = 7.70e-7`.
- **Exact `T=1` Stateful Decode Crossover:**
  - `B=1, T=64k`: `Gauge-GDN (V-only)` holds `0.012 GB` constant state vs. `12.002 GB` for `Gauge-RoPE` (`1,000×` smaller; `1.267` vs. `0.908 ms/tok`).
  - `B=8, T=64k`: `Gauge-GDN (V-only)` crosses over **faster** (**`1.259` vs. `1.637 ms/tok`**, `6,354` vs. `4,888 tok/s`) with **`0.095 GB` vs. `96.013 GB`** (`1,011×` VRAM cut).
  - `B=32, T=16k`: `Gauge-GDN (V-only)` already leads (**`1.267` vs. `1.674 ms/tok`**; `0.381` vs. `96.051 GB`).
  - `B=32, T=64k`: `Gauge-GDN (V-only)` is **`4.62×` faster** (**`1.263` vs. `5.841 ms/tok`**, `25,339` vs. `5,479 tok/s`; `Role-Split` `2.89×` faster at `2.021 ms`) with **`1,008×` smaller KV/state VRAM** (**`0.381 GB` vs. `384.051 GB`** at 24 layers).

---

## Repository Layout & Quickstart

- `gauge_seq/quat_ops.py` — Exact $SU(2)/SO(3)$ algebra, `quat_exp` (`half_angle=True`), `quat_cayley2`, `quat_cayley2x2`, `O(log T)` scan + exact `O(T)` Lie VJP.
- `gauge_seq/triton_quat.py` — Fused Triton `BLOCK_T=128` 3-level `half_angle` `quat_exp` scan + VJP + 18-FLOP Rodrigues kernels (with exact PyTorch CPU/`fp64` fallback).
- `gauge_seq/softmax_gauge.py` — `O(T)` `GaugeRoPELayer` with parallel SDPA + exact `T=1` cached KV decode.
- `gauge_seq/linear_gauge.py` — `O(1)` `GaugeGDNLayer` wrapping unmodified FLA `chunk_gated_delta_rule` + exact `T=1` recurrent matrix-state decode.
- `gauge_seq/panorama_symmetric.py` — Strictly symmetric 360° panorama world model (`symmetric_residual` and `symmetric_skip` modes, zero `x_embed` bypass, `0.0` blind-rollout GT leak).
- `scripts/modal_closing_unit_a.py` — Pre-registered Modal H100 runner (`--exp decode` and `--exp panorama --seeds 0,1,2`).
- `paper/main.tex` & `paper/gauge_sequence_models.pdf` — 10-page unified flagship manuscript.

```bash
PYTHONPATH=. pytest -q tests/          # 34/34 unit tests passing
PYTHONPATH=. python3 scripts/quickstart.py
```
