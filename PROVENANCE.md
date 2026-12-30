# Provenance & Predecessor Audit Trail (`gauge-sequence-models`)

This unified repository consolidates the non-Abelian $SO(3)\oplus 1$ research line previously developed across two standalone predecessor repositories. All historical code, pre-registrations, and raw JSON artifacts remain immutably preserved at the exact commits and tags below:

## 1. Predecessor Repo A — `metanoetes/gauge-rope` (`O(T)` Softmax Gauge Attention)
- **GitHub URL:** `https://github.com/metanoetes/gauge-rope`
- **Final Frozen Tag & Commit:** `v1.6.2` (`28be81ddbd372d5ea25003d4ad76a6aadd0ddcf8`, pushed `2026-12-29`)
- **Carried Evidence:**
  - Stage-1 causal representation-vs-readout double dissociation on $A_5$ (`186` matched 2-layer runs, `n = 3–5` seeds/arm): both `Gauge-RoPE` (`0.31°`) and `SO(3) Q/K-only` (`0.60°`) learn sub-degree $I_{60}$ irreps, yet `Q/K-only` collapses live (`1.6%` in `v14` 3-seed confirmation; `1.3%` in `v13` probe) while its pre-attention probe stays `100.0%` through `L = 512`, cross-swap into frozen `Gauge-RoPE` hits `99.7%`, and frozen-$\alpha$ `V`-ablation crashes `Gauge-RoPE` to `1.4%–2.5%`.
  - Joint $A_5+\text{MQAR}$ wedge (`0.962/0.804` vs. `PaTH` `0.093/0.040`, `GDN+NoPE` `0.108/0.054`, `DeltaProduct(2)+NoPE` `0.733/0.469` layer / `0.103/0.050` head).
  - Stage-4 `1.2B` GQA H100 systems (`85.4%–92.5%` train across `T=1k–16k`, `88.0%–95.8%` symmetric fused `T=1` CUDAGraph decode, `0.0634°` drift / `4.0e-6` bwd err at `64k`, `0.999664` hybrid `124 FP8 + 4 BF16` KV).
- **Retained as Boundary / Pruned From Main Narrative:** Exploratory Stage-3 real-BPE transfer (`0/3` seeds passing all four criteria) and task-specific `snap32`/`j=0` fixed-sink `4k` cures are kept strictly in the archived `gauge-rope v1.6.2` record rather than headlined in the unified manuscript.

## 2. Predecessor Repo B — `gauge-gdn` (`O(1)` Linear Gauge Gated DeltaNet)
- **Local Frozen Tag & Commit:** `v1.0-artifacts` (`91296b02b81d9686481ee9a72a38832f448fe23f`) → `v1.0` (`6f7b3cc066099020e8bab773fc2d8d1329216bcc`) → **`v1.0.1`** (`c153453`, code-vs-manuscript math/spec errata & disclosure closure, `2026-12-29`)
- **Carried Evidence:**
  - Proposition 1 exact two-sided conjugation into 100% unmodified `fla.ops.gated_delta_rule.chunk_gated_delta_rule` (`4.774e-15` `fp64` memory error, `0.999984` `bf16` H100 cosine, `0.81–0.87×` stock FLA flat through `64k`).
  - 3-seed Phase-0 continuous 3D landmark loops (`1.64° ± 0.44°`, `0.9948 Ray@5°` at `12×`), discrete $A_5$ (`0.9863/0.9167`), and $180^\circ$ `a5_double_swap` (`0.9434/0.8027` via `quat_cayley2x2`), plus single-seed `A_5 ∪ S_5` hybrid double dissociation and `Alpha-Collapse Lockout` slow-$\alpha$ mitigation (`0.115 → 0.531`).
  - 3-seed `v1.1` real 360° Poly Haven panoramas (`40` unseen scenes, `V-only` `18.51 / 18.15 / 18.11 dB`, `+3.13–3.54 dB` over non-$SO(3)$ baselines, `I2b` `-4.37` to `-4.93 dB`) — subsequently re-confirmed under strictly symmetric residual inputs (`zero x_embed skip bypass`, half-angle `quat_exp < 2.5 rad < π`) plus Seed-0 `Mamba-2/SSD` and gate-only pre-norm controls in `v1.1.0–v1.1.2` (`results/u1_g1_symmetric_panorama_h100.json`, `results/u1_g1_controls_s0_h100.json`, `results/u1_v111_surgical_closure_h100.json`).
- **Pre-Registration SHA-256 Prefixes (Frozen at `v1.0-artifacts`):** `PREREG_P0` (`0dc96366`), `P0_v1.1` (`e555ec8d`), `P0_v1.2` (`36a03611`), `P1_PANORAMA` (`9dfd5256`), `P1_v1.1` (`8c30dfc4`), `P2_124M` (`abcaff29`), `P2_v1.1` (`077edb9f`).

## 3. Vendored Predecessor JSONs & Explicit Gap-3 Scope Note (`v1.1.3`)
- All `35` predecessor raw JSON artifacts underlying Abstract Law (1), Fig. 2, Table 1A/1B (all 3 seeds, including `PaTH` and Seed-0 `phase0_*`), Table 4 (all 8 arms), §2.1 (`phase1_fla_systems_h100_triton.json` `0.999984` `bf16` cosine & `0.81–0.87×` `64k` FLA throughput), and §5(3) are vendored directly inside [`results/carried_predecessors/`](results/carried_predecessors/) (`25` from `gauge-rope v1.6.2`, `10` from `gauge-gdn v1.0.1`) with verified SHA-256 digests in [`results/carried_predecessors/SHA256SUMS.txt`](results/carried_predecessors/SHA256SUMS.txt), so `paper/generate_figures.py` and every paper table are 100% self-contained in a standalone clone (while the `4.77e-15` `fp64` Proposition 2 identity is directly reproduced on demand by `tests/test_unmodified_kernels.py::test_proposition1_exact_two_sided_gdn_reduction_fp64`).
- **Explicit Pre-Registration Scope Note (`PREREG_UNIFIED_V1.md` Gap 3):** Table 4 retains the frozen predecessor `124M` negative-boundary runs candidly without executing optional Gap-3 Exp 3 (`~$4` follow-up controls), as the `124M` section reports a negative boundary rather than a positive headline claim.

## 4. Sibling Abelian / Event-Clock Repos (Kept Separate by Design)
- **`metanoetes/helical-mrope`** (`v2.1.3` + 52 HuggingFace checkpoints & 6 Stage 15B/16A local checkpoints) — Unit B (2D+T video event-clock & trainable patch-level physical KV eviction).
- **`metanoetes/state-gated-rope`** (`v0.6.13`) — 1D Abelian text/speech foundation & `350M/1.2B` Chinchilla compute-grant vehicle.
