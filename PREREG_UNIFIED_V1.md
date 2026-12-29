# Pre-Registration: Unified Unit A Closing Experiments (`PREREG_UNIFIED_V1.md`)

- **Date:** `2026-12-29` (**committed to git BEFORE launching any GPU jobs**)
- **Repository:** `gauge-sequence-models` (unifying `gauge-rope v1.6.2` + `gauge-gdn v1.0.1`)
- **Total Hard Budget Cap:** **`$10.50`** on Modal H100 (Exp 1: `<= $6.00`, Exp 2: `<= $0.50`, Optional Exp 3: `<= $4.00`)

---

## Motivation — Closing the Three Remaining Scientific Gaps of Unit A

Our cross-repo adversarial audit of `gauge-rope v1.6.2` and `gauge-gdn v1.0.1` isolated three specific, cheaply falsifiable gaps required for a clean 10-page flagship manuscript:

1. **Gap 1 — Phase-1 `x_embed` Skip Asymmetry & `quat_exp` Half-Angle Clamp (`Exp 1`, `~$5.50`):**
   In `gauge-gdn v1.1`, `PanoramaWMBlock` passed raw `x_embed` into layers `L0–L3` for gauge/phase arms (`sfda`, `gauge_gdn_*`, `gauge_rope_exp`) while `gdn_pure`, `deltaproduct2_pure`, and `sliding_window_softmax` read only post-RMSNorm `x_norm`; additionally `quat_exp` used angle `2||w||` so `max_norm = 2.5` permitted `286°` wraps.
   - **Clean Fix:** In `gauge_seq/panorama_symmetric.py`, **every arm** receives identical inputs under **`input_mode="symmetric_residual"`** (zero `x_embed` bypass to `L1–L3`; every layer reads only its own residual stream `x`, with pre-norm `x` available symmetrically to every mixer) AND uses half-angle `quat_exp` (`SO(3)` angle `== ||w||`, `smooth_norm_clamp(..., max_norm=2.5)` strictly `< 2.5 rad < pi`).
   - **Optional Sensitivity Check (`s0`):** Also run `gdn_pure` and `deltaproduct2_pure` under `input_mode="symmetric_skip"` (explicitly concatenating/projecting `x_embed` into every layer of the baseline mixers) to verify whether giving baselines direct `L1–L3` `x_embed` access closes the gap at all.

2. **Gap 2 — `T = 1` Stateful Inference Decode Latency & KV/State VRAM (`Exp 2`, `< $0.50`):**
   `gauge-gdn` Table 1 timed single-layer **training** fwd+bwd (where `Gauge-GDN` used `55%` *more* training activation VRAM than SDPA at `64k`: `8.39` vs. `5.42 GB`), leaving the actual `O(1)` vs. `O(T)` **inference decode** advantage unmeasured!
   - **Clean Fix:** Benchmark true step-by-step stateful `T = 1` decode (`d = 2048, H = 16, d_head = 128`, `bf16`, `L = 1` and `24L` analytical/live VRAM) across horizons `T_ctx ∈ {1024, 4096, 16384, 65536}` and batch sizes `B ∈ {1, 8, 16, 32}` comparing `O(T)` `GaugeRoPELayer` (growing KV cache) vs. `O(1)` `GaugeGDNLayer` (fixed `H × d_v × d_k` matrix state) vs. stock `GDN` and `RoPE`, reporting both latency (`ms/tok`, `tok/s`) and live peak state/KV VRAM (MB).

3. **Gap 3 (Optional) — Reconciled `124M` LM Boundary (`Exp 3`, `~$4.00`):**
   If retaining a quantitative `124M` LM boundary table in the merged paper (rather than citing the frozen `gauge-rope v1.6.2` & `gauge-gdn v1.0.1` negative boundaries concisely), train two missing fair controls on the exact `85%` FineWeb + `15%` Python `500M`-token split (`Seed 0`):
   - `2V + 10Ab` pure-Abelian `state-gated-rope` control (`123.5M` params) against `gauge-rope v1.6.2`;
   - **Unclamped / algebraic `SO(2)-GDN`** (`4*atan(w/2)` instead of `2.5*tanh(w/2.5)`) + half-angle `c = 1.5` `SO(3)-GDN` against `gauge-gdn v1.0.1`.

---

## Locked Pass / Falsification Gates (Reported Verbatim)

- **U1-G0 (Unit-Test & Parity Gate, `$0` CPU):** `100%` passing `tests/` verifying: (a) `quat_exp` exact `SO(3)` angle `== ||w||` (`< 1e-13`), (b) `quat_cayley2` (`||w|| = 2`) and `quat_cayley2x2` (`0.8284`) `180°` norms & slopes, (c) `fp64` `gradcheck` on `parallel_quat_scan` and `fast_quat_exp_scan`, (d) Prop 1 (`< 1e-13` `fp64`), (e) exact parallel-vs-`T=1`-decode parity (`< 1e-5` `fp32`) for BOTH `GaugeRoPELayer` and `GaugeGDNLayer`, and (f) exact zero-skip-asymmetry perturbation test across all panorama arms.
- **U1-G1 (Symmetric 360° Panorama Confirmation, 3 seeds `{0, 1, 2}`):** Under strictly symmetric `symmetric_residual` inputs (zero `x_embed` bypass) and half-angle `quat_exp`:
  - `gauge_gdn_v_exp` beats `gdn_pure`, `deltaproduct2_pure`, and `sfda_abelian_qk` on `OOD_L128`, `OOD_L256`, and `Loop128` with 3-seed paired `t`-95% CIs (`df = 2`) strictly `> 0` and mean `Loop128` margin `>= +2.5 dB`;
  - `I2b` rank-1 abelianization drops `gauge_gdn_v_exp` by `>= 3.0 dB` (CI strictly `< 0`);
  - `gauge_rope_exp` remains the `O(T)` ceiling above `gauge_gdn_v_exp`, confirming the clean `O(1)`-vs-`O(T)` Pareto frontier.
  - **Honest Failure Rule:** If `gdn_pure` or `deltaproduct2_pure` recovers under `symmetric_skip` or `gauge_gdn_v_exp` drops below `+2.5 dB` under `symmetric_residual`, report the exact symmetric numbers verbatim without spin.
- **U1-G2 (`T = 1` Inference Decode Crossover):** Measure exact `T = 1` decode latency and live KV/state VRAM from `1k` to `64k` at `B ∈ {1, 8, 16, 32}` on H100; confirm `Gauge-GDN` maintains flat `O(1)` decode latency and `O(1)` state VRAM while `Gauge-RoPE` scales linearly with `T_ctx` (or OOMs at `B = 32, T = 64k`).
