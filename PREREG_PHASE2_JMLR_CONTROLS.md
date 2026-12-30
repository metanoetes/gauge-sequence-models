# Pre-Registration: Phase 2 — JMLR Geometric Controls (`SO(2)` V-Only, Explicit Pose Integrator, & 40-Scene Cluster Bootstrap)

**Date:** 2026-12-29  
**Repository:** `gauge-sequence-models` (`v1.1.4` → JMLR submission)  
**Hard Modal H100 Spend Cap:** `\$3.00` (expected `~\$1.50–\$2.10` across 5 matched 3-seed arms + deterministic geometric baselines)

---

## 1. Scientific Question & Referee-Identified Gaps

External pre-submission review identified two decisive missing controls on the $360^\circ$ real-pixel panorama benchmark (`U1-G1`):
1. **Abelian Value-Only Transport Control (`SO(2)` on $V$):** Our prior Abelian baseline (`sfda_abelian_qk`) rotated $Q/K$ rather than $V$, and zero-retrain rank-1 projection (`I2b`) perturbs directional capacity alongside commutativity. To cleanly separate **non-Abelian $SO(3)$ geometry** from **rotating the value side of Gated DeltaNet memory**, we train two strictly parameter-matched Abelian $V$-only controls from scratch across all 3 seeds `{0, 1, 2}`:
   - **`so2_gdn_v_graded`**: Graded $1 \oplus SO(2) \oplus 1$ on $V$ (`b4 = d_head // 4 = 16` commuting planar rotations/head; exact V-side analog of `sfda_abelian_qk`).
   - **`so2_gdn_v_full`**: Maximal-torus $SO(2)^{d_h/2} \subset SO(d_h)$ on $V$ (`d_head // 2 = 32` commuting planar rotations/head rotating **100% of value dimensions**, strictly more rotated dimensions than $SO(3) \oplus 1$'s 75%!).
2. **Explicit $SO(3)$ Pose-Integrating Scene-Reconstruction Baselines:** Zero-learning geometric reference baselines receiving **exclusively** the 20 observed prefix frames and causal relative angular increments $\Delta\omega_t$ (starting from arbitrary $\hat{R}_0 = I_3$, zero ground-truth global pose access):
   - **`explicit_pose_reproj_rgb`**: Exact causal Rodrigues pose integration $\hat{R}_t = \hat{R}_{t-1} \exp([\Delta\omega_t]_\times)$ + multi-view pinhole ray reprojection and smooth view-angle feathering directly from the 20 observed RGB prefix images (geometric-engineering ceiling bypassing the 512-d AE bottleneck).
   - **`explicit_pose_latent_1nn` / `explicit_pose_latent_knn`**: Same exact causal pose integration retrieving nearest-pose or geodesic-weighted observed AE latents and decoding through the shared ResNet AE (pose-integrated reference inside the identical 512-d AE bottleneck).
3. **40-Scene Cluster-Paired Bootstrap 95% CIs:** Alongside 3-seed Student-$t$ CIs, persist per-episode `(128,)` PSNR arrays across all 6 evaluation splits (`id_L16`, `ood_L64`, `ood_L128`, `ood_L256`, `commutator_L64`, `closed_loop_L128`) and compute cluster-paired bootstrap 95% CIs (`2,000` resamples) clustered over the `40` independent strictly unseen Poly Haven panoramas.

---

## 2. Locked Protocol

- **Data & Evaluation:** Identical cached `/vol/panoramas/polyhaven_200_256x512.npy` (`160` train / `40` strictly unseen test scenes), identical frozen `ae_64x64_512d_n200_s2500.pt`, identical `eval_rng = np.random.default_rng(20261229)` 6-split `n_eval_ep = 128` suite, identical `input_mode = "symmetric_residual"`, `wm_steps = 3000`, `batch_size = 32`, `seeds = {0, 1, 2}`, and matched `13.06M–13.10M` parameter count (`d_ff % 16 == 0`, `< 1%` spread).
- **Arms evaluated side-by-side (`5` learned 3-seed arms + `3` deterministic geometric baselines):**
  - Learned (3 seeds each): `gdn_pure`, `so2_gdn_v_graded`, `so2_gdn_v_full`, `gauge_gdn_v_exp`, `gauge_gdn_rolesplit_exp`.
  - Geometric baselines (zero training): `explicit_pose_reproj_rgb`, `explicit_pose_latent_1nn`, `explicit_pose_latent_knn`.
- **Output Artifact:** `results/phase2_jmlr_panorama_controls.json` (zero modification to frozen `PREREG_UNIFIED_V1.md` or `results/u1_*.json`).

---

## 3. Pre-Registered Pass / Falsification Gates

| Gate | Criterion |
|---|---|
| **JMLR-G1 (Exact Math & Symmetry)** | Both `so2_gdn_v_graded` and `so2_gdn_v_full` pass `< 1e-5` `T=1` `step_decode` parity, exact $SO(2)$ commutativity (`< 1e-6`), `< 1%` parameter spread vs. `gdn_pure`, and `0.0` blind-rollout ground-truth leak. |
| **JMLR-G2 (Non-Abelian Separation vs. Abelian V-Only)** | `gauge_gdn_v_exp` (and `gauge_gdn_rolesplit_exp`) outperforms **both** `so2_gdn_v_graded` and `so2_gdn_v_full` on `ood_L128`, `commutator_L64`, and `closed_loop_L128` across `3/3` seeds AND with 40-scene cluster-paired bootstrap 95% CIs strictly `> 0`. |
| **JMLR-G3 (Pose-Integrator Reference Bounds)** | `explicit_pose_reproj_rgb` verifies exact causal pose integration (`< 1e-5` relative rotation error vs. ground-truth `R_0^T R_t`) and reports the exact geometric ceiling + AE-bottlenecked latent-retrieval references candidly alongside learned models. |
| **JMLR-G4 (Replication & Dual Uncertainty)** | `gauge_gdn_v_exp` vs. `gdn_pure` replicates `+3.0+ dB` on `ood_L128` and `closed_loop_L128` with both 3-seed paired $t$-CIs and 40-scene cluster-paired bootstrap 95% CIs strictly `> 0`. |
