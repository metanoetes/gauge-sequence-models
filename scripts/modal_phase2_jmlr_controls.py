"""Phase 2 JMLR Geometric Controls on Modal H100 (`PREREG_PHASE2_JMLR_CONTROLS.md`).

Closes all referee-identified panorama controls in ~8 minutes wall-clock (~$1.60 total H100):
  1. Two from-scratch Abelian SO(2) V-only transport controls across 3 seeds `{0, 1, 2}`:
       - `so2_gdn_v_graded` (1 + SO(2) + 1 graded, exact V-side analog of SFDA)
       - `so2_gdn_v_full`   (maximal-torus SO(2)^{d_h/2} rotating 100% of value channels!)
  2. Explicit zero-learning SO(3) pose-integrating scene-reconstruction baselines (operating
     strictly on the 20 observed prefix frames + causal relative `d_omega`, ZERO GT pose leak):
       - `explicit_pose_reproj_rgb`  (multi-view pinhole ray reprojection — geometric ceiling)
       - `explicit_pose_latent_1nn`  (exact pose-integrated nearest-pose AE latent retrieval)
       - `explicit_pose_latent_knn`  (exact pose-integrated geodesic-weighted AE latent retrieval)
  3. Same-container matched 3-seed evaluation of `gdn_pure`, `gauge_gdn_v_exp`, and
     `gauge_gdn_rolesplit_exp` saving per-episode `(128,)` PSNR arrays on all 6 splits for
     BOTH 3-seed paired Student-t 95% CIs AND 40-scene cluster-paired bootstrap 95% CIs!

Usage:
  caffeinate -i env MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
    ../state-gated-rope/.venv/bin/modal run scripts/modal_phase2_jmlr_controls.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_REPO_DIR = Path(__file__).resolve().parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

_SIBLING_MODAL = _REPO_DIR.parent / "state-gated-rope" / ".modal.toml"
if "MODAL_CONFIG_PATH" not in os.environ and _SIBLING_MODAL.exists():
    os.environ["MODAL_CONFIG_PATH"] = str(_SIBLING_MODAL)

import modal

H100_RATE_PER_SEC = 4.29 / 3600.0
VOL_NAME = "gauge-gdn-panoramas"
VOL_MOUNT = "/vol/panoramas"

app = modal.App("gauge-seq-phase2-jmlr-controls")
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

gpu_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "triton>=3.1.0",
        "numpy",
        "pillow",
        "einops",
        "flash-linear-attention",
    )
    .add_local_python_source("gauge_seq")
)


def _per_episode_psnr(pred_views: Any, gt_views: Any, eval_mask: Any) -> List[float]:
    """Compute per-episode PSNR (dB) over masked rollout frames for shape `(B, T, 3, S, S)`."""
    import torch

    B = int(pred_views.shape[0])
    out: List[float] = []
    for b in range(B):
        m = eval_mask[b]
        mse = float((pred_views[b][m] - gt_views[b][m]).float().pow(2).mean().item())
        out.append(round(-10.0 * math.log10(max(mse, 1e-10)), 4))
    return out


@app.function(
    image=gpu_image,
    gpu="H100",
    volumes={VOL_MOUNT: vol},
    timeout=3600,
    scaledown_window=2,
    single_use_containers=True,
)
def run_phase2_seed_h100(
    seed: int,
    wm_steps: int = 3000,
    batch_size: int = 32,
    run_pose_baselines: bool = False,
) -> Dict[str, Any]:
    """Train & evaluate all 5 Phase-2 arms for ONE seed (saving per-episode PSNR for 40-scene bootstrap)."""
    import numpy as np
    import torch
    import torch.nn.functional as F
    from gauge_seq.panorama_data import (
        PanoramaAutoencoder,
        compute_psnr,
        compute_ssim_simple,
        generate_panorama_train_batch_gpu,
        generate_panorama_trajectories,
        make_pinhole_rays,
        render_pinhole_views,
    )
    from gauge_seq.panorama_symmetric import SymmetricPanoramaWorldModel
    from gauge_seq.pose_baseline import (
        integrate_so3_poses,
        pose_indexed_latent_retrieval,
        reproject_multiview_rgb,
    )

    device = torch.device("cuda")
    t_start = time.time()
    vol.reload()

    npy_path = Path(VOL_MOUNT) / "polyhaven_200_256x512.npy"
    meta_path = Path(VOL_MOUNT) / "polyhaven_200_256x512_meta.json"
    ae_ckpt = Path(VOL_MOUNT) / "ae_64x64_512d_n200_s2500.pt"
    assert npy_path.exists() and meta_path.exists() and ae_ckpt.exists()

    meta = json.loads(meta_path.read_text())
    arr = np.load(npy_path)
    n_train = int(meta["n_train"])
    panos_gpu = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32) / 255.0
    train_panos = panos_gpu[:n_train]
    test_panos = panos_gpu[n_train:]
    n_test = int(len(test_panos))
    base_rays = make_pinhole_rays(img_size=64, fov_deg=90.0, device=device)

    ae = PanoramaAutoencoder(latent_dim=512).to(device)
    ae.load_state_dict(torch.load(ae_ckpt, map_location=device))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    # Identical latent normalization stats to U1-G1
    torch.manual_seed(101)
    with torch.no_grad():
        q_val = F.normalize(torch.randn(256, 1, 4, device=device), dim=-1)
        w_r, x_r, y_r, z_r = q_val.unbind(-1)
        R_val = torch.stack(
            [
                torch.stack([1 - 2 * (y_r * y_r + z_r * z_r), 2 * (x_r * y_r - z_r * w_r), 2 * (x_r * z_r + y_r * w_r)], dim=-1),
                torch.stack([2 * (x_r * y_r + z_r * w_r), 1 - 2 * (x_r * x_r + z_r * z_r), 2 * (y_r * z_r - x_r * w_r)], dim=-1),
                torch.stack([2 * (x_r * z_r - y_r * w_r), 2 * (y_r * z_r + x_r * w_r), 1 - 2 * (x_r * x_r + y_r * y_r)], dim=-1),
            ],
            dim=-2,
        )
        tr_imgs = render_pinhole_views(train_panos[torch.arange(256, device=device) % n_train], R_val, base_rays)[:, 0]
        z_tr = ae.encode(tr_imgs)
        z_mean = z_tr.mean(dim=0, keepdim=True)
        z_std = z_tr.std(dim=0, keepdim=True).clamp(min=1e-4)

    def encode_norm(views: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            B_, T_ = views.shape[:2]
            flat = views.reshape(B_ * T_, 3, 64, 64)
            zs = [ae.encode(flat[s : s + 512]) for s in range(0, flat.shape[0], 512)]
            return (torch.cat(zs, dim=0).view(B_, T_, 512) - z_mean) / z_std

    def decode_denorm(z_norm: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            z_raw = z_norm.float() * z_std + z_mean
            lead = z_raw.shape[:-1]
            flat = z_raw.reshape(-1, 512)
            imgs = [ae.decode(flat[s : s + 512]) for s in range(0, flat.shape[0], 512)]
            return torch.cat(imgs, dim=0).view(*lead, 3, 64, 64)

    # Identical 6-split 128-episode unseen evaluation suite (`n_test = 40` unique unseen scenes)
    eval_specs = [
        ("id_L16", 20, 16, "random"),
        ("ood_L64", 20, 64, "random"),
        ("ood_L128", 20, 128, "random"),
        ("ood_L256", 20, 256, "random"),
        ("commutator_L64", 20, 64, "commutator_loop"),
        ("closed_loop_L128", 20, 128, "closed_loop_return"),
    ]
    n_eval_ep = 128
    scene_ids = [int(i % n_test) for i in range(n_eval_ep)]
    eval_cache: Dict[str, Tuple[Any, torch.Tensor, torch.Tensor]] = {}
    floors: Dict[str, Dict[str, Any]] = {"AE_ORACLE": {}, "MEAN_PREFIX": {}}
    eval_rng = np.random.default_rng(20261229)
    for name, n_pref, n_roll, mode in eval_specs:
        ep = generate_panorama_trajectories(n_eval_ep, n_prefix=n_pref, n_rollout=n_roll, rng=eval_rng, mode=mode, device=device)
        p_idx = torch.arange(n_eval_ep, device=device) % n_test
        gt_views = render_pinhole_views(test_panos[p_idx], ep.R_c2w, base_rays)
        z_gt = encode_norm(gt_views)
        eval_cache[name] = (ep, gt_views, z_gt)
        if run_pose_baselines:
            mask = ep.eval_mask
            ae_views = decode_denorm(z_gt)
            floors["AE_ORACLE"][name] = {
                "psnr": round(compute_psnr(ae_views[mask], gt_views[mask]), 2),
                "psnr_ep": _per_episode_psnr(ae_views, gt_views, mask),
            }
            z_mp = z_gt[:, ep.prefix_obs_idx].mean(dim=1, keepdim=True).expand_as(z_gt)
            mp_views = decode_denorm(z_mp)
            floors["MEAN_PREFIX"][name] = {
                "psnr": round(compute_psnr(mp_views[mask], gt_views[mask]), 2),
                "psnr_ep": _per_episode_psnr(mp_views, gt_views, mask),
            }

    # Explicit Zero-Learning SO(3) Pose-Integrating Scene-Reconstruction Baselines (run once on seed 0)
    pose_baselines: Dict[str, Dict[str, Any]] = {}
    if run_pose_baselines:
        pose_baselines = {
            "explicit_pose_reproj_rgb": {},
            "explicit_pose_latent_1nn": {},
            "explicit_pose_latent_knn": {},
        }
        max_rot_err = 0.0
        with torch.no_grad():
            for name, _, _, _ in eval_specs:
                ep, gt_views, z_gt = eval_cache[name]
                R_hat = integrate_so3_poses(ep.d_omega)
                R_rel_gt = torch.matmul(ep.R_c2w[:, 0:1].transpose(-1, -2), ep.R_c2w)
                max_rot_err = max(max_rot_err, float((R_hat - R_rel_gt).abs().max().item()))

                pref_idx = ep.prefix_obs_idx
                R_pref = R_hat[:, pref_idx]
                pref_rgb = gt_views[:, pref_idx]
                pref_z = z_gt[:, pref_idx]

                # Evaluate strictly over eval_mask positions (identical rollout frames as learned models)
                mask = ep.eval_mask  # (B, T)
                eval_t_idx = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
                R_q = R_hat[:, eval_t_idx]
                gt_q = gt_views[:, eval_t_idx]

                rec_rgb_chunks = []
                for s in range(0, n_eval_ep, 32):
                    rec_rgb_chunks.append(
                        reproject_multiview_rgb(pref_rgb[s : s + 32], R_pref[s : s + 32], R_q[s : s + 32], base_rays)
                    )
                rec_rgb = torch.cat(rec_rgb_chunks, dim=0)
                mask_q = torch.ones((n_eval_ep, len(eval_t_idx)), device=device, dtype=torch.bool)
                pose_baselines["explicit_pose_reproj_rgb"][name] = {
                    "psnr": round(compute_psnr(rec_rgb.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 2),
                    "ssim": round(compute_ssim_simple(rec_rgb.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 4),
                    "psnr_ep": _per_episode_psnr(rec_rgb, gt_q, mask_q),
                }

                # Pose-indexed AE-latent retrieval (strict 1-NN and soft k-NN with temp=0.25 rad)
                for lbl, temp in (("explicit_pose_latent_1nn", 0.0), ("explicit_pose_latent_knn", 0.25)):
                    zq = pose_indexed_latent_retrieval(pref_z, R_pref, R_q, temp_rad=temp)
                    img_q = decode_denorm(zq)
                    pose_baselines[lbl][name] = {
                        "psnr": round(compute_psnr(img_q.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 2),
                        "ssim": round(compute_ssim_simple(img_q.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 4),
                        "cos": round(float(F.cosine_similarity(zq.reshape(-1, 512), z_gt[:, eval_t_idx].reshape(-1, 512), dim=-1).mean().item()), 4),
                        "psnr_ep": _per_episode_psnr(img_q, gt_q, mask_q),
                    }
        assert max_rot_err < 1e-4, f"Causal pose integration drift {max_rot_err}"
        pose_baselines["max_causal_pose_rot_err"] = round(max_rot_err, 8)
        print(
            f"[Pose Baselines] rot_err={max_rot_err:.2e} | "
            f"Reproj OOD128={pose_baselines['explicit_pose_reproj_rgb']['ood_L128']['psnr']:.2f} "
            f"Loop128={pose_baselines['explicit_pose_reproj_rgb']['closed_loop_L128']['psnr']:.2f} | "
            f"Lat1NN OOD128={pose_baselines['explicit_pose_latent_1nn']['ood_L128']['psnr']:.2f} "
            f"Loop128={pose_baselines['explicit_pose_latent_1nn']['closed_loop_L128']['psnr']:.2f} | "
            f"LatKNN OOD128={pose_baselines['explicit_pose_latent_knn']['ood_L128']['psnr']:.2f} "
            f"Loop128={pose_baselines['explicit_pose_latent_knn']['closed_loop_L128']['psnr']:.2f}",
            flush=True,
        )

    @torch.no_grad()
    def eval_wm_full(model: SymmetricPanoramaWorldModel, splits: Optional[List[str]] = None) -> Dict[str, Any]:
        model.eval()
        res: Dict[str, Any] = {}
        for name, _, _, _ in eval_specs:
            if splits is not None and name not in splits:
                continue
            ep, gt_views, z_gt = eval_cache[name]
            preds = []
            for s in range(0, n_eval_ep, 32):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zp = model(z_gt[s : s + 32], ep.is_obs[s : s + 32], ep.d_omega[s : s + 32], use_fla=True)
                preds.append(zp.float())
            z_pred = torch.cat(preds, dim=0)
            mask = ep.eval_mask
            eval_t_idx = torch.nonzero(mask[0], as_tuple=False).squeeze(-1)
            zp_q = z_pred[:, eval_t_idx]
            zg_q = z_gt[:, eval_t_idx]
            gt_q = gt_views[:, eval_t_idx]
            img_q = decode_denorm(zp_q)
            mask_q = torch.ones((n_eval_ep, len(eval_t_idx)), device=device, dtype=torch.bool)
            res[name] = {
                "psnr": round(compute_psnr(img_q.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 2),
                "ssim": round(compute_ssim_simple(img_q.reshape(-1, 3, 64, 64), gt_q.reshape(-1, 3, 64, 64)), 4),
                "cos": round(float(F.cosine_similarity(zp_q.reshape(-1, 512), zg_q.reshape(-1, 512), dim=-1).mean().item()), 4),
                "psnr_ep": _per_episode_psnr(img_q, gt_q, mask_q),
            }
        return res

    @torch.no_grad()
    def fit_u1_axes(model: SymmetricPanoramaWorldModel) -> List[object]:
        ep, _, z_gt = eval_cache["ood_L64"]
        model.eval()
        model.set_knockout(None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(z_gt[:16], ep.is_obs[:16], ep.d_omega[:16], use_fla=True)
        out_axes: List[object] = []
        for om_dict in model.collect_last_omegas():
            if not om_dict:
                out_axes.append(None)
                continue
            side_map: Dict[str, torch.Tensor] = {}
            for side, w_t in om_dict.items():
                w = w_t.float()
                _, H_, _, B4_, _ = w.shape
                u1 = torch.zeros(1, H_, 1, B4_, 3, device=device)
                for hi in range(H_):
                    for bi in range(B4_):
                        _, _, vh = torch.linalg.svd(w[:, hi, :, bi, :].reshape(-1, 3), full_matrices=False)
                        u1[0, hi, 0, bi] = vh[0]
                side_map[side] = u1
            out_axes.append(side_map)
        return out_axes

    cache_dir = Path(VOL_MOUNT) / f"phase2_jmlr_controls_s{wm_steps}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    arms_out: Dict[str, Any] = {}

    for arm in SymmetricPanoramaWorldModel.PHASE2_CONTROL_ARMS:
        rec_p = cache_dir / f"{arm}_s{seed}.json"
        if rec_p.exists():
            rec = json.loads(rec_p.read_text())
            print(f"  [Phase 2 s{seed}] CACHE HIT {arm}", flush=True)
            arms_out[arm] = rec
            continue

        s_val = 42 + 1009 * int(seed)
        t_a = time.time()
        torch.manual_seed(s_val)
        torch.cuda.manual_seed_all(s_val)
        np.random.seed(s_val)
        rng = np.random.default_rng(s_val)

        model = SymmetricPanoramaWorldModel(
            arm=arm,
            latent_dim=512,
            d_model=512,
            n_heads=8,
            n_layers=4,
            base_d_ff=1360,
            input_mode="symmetric_residual",
            window_size=24,
        ).to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(model.build_param_groups(weight_decay=1e-2), lr=1.0e-3)
        warmup = max(100, wm_steps // 15)
        lr_max, lr_min = 1.0e-3, 5.0e-5
        last_loss = 0.0
        n_nan = 0

        for step in range(1, wm_steps + 1):
            model.train()
            if step <= warmup:
                lr = lr_max * (step / warmup)
            else:
                prog = (step - warmup) / max(1, wm_steps - warmup)
                lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
            for pg in opt.param_groups:
                pg["lr"] = lr

            n_roll = int(rng.integers(4, 13)) if step <= int(0.20 * wm_steps) else int(rng.integers(8, 25))
            tr_mode = "closed_loop_return" if (step > int(0.25 * wm_steps) and n_roll >= 16 and step % 5 == 0) else "random"
            ep = generate_panorama_train_batch_gpu(batch_size, n_prefix=20, n_rollout=n_roll, device=device, mode=tr_mode)
            p_idx = torch.randint(0, n_train, (batch_size,), device=device)
            views = render_pinhole_views(train_panos[p_idx], ep.R_c2w, base_rays)
            z_gt = encode_norm(views)

            with torch.autocast("cuda", dtype=torch.bfloat16):
                z_pred = model(z_gt, ep.is_obs, ep.d_omega, use_fla=True)
                roll_start = 2 * 20 - 1
                zp_r, zg_r = z_pred[:, roll_start:], z_gt[:, roll_start:]
                loss = F.mse_loss(zp_r, zg_r) + 0.25 * (
                    1.0 - F.cosine_similarity(zp_r.float(), zg_r.float(), dim=-1).mean()
                )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if torch.isfinite(gn):
                opt.step()
                last_loss = float(loss.item())
            else:
                n_nan += 1
                opt.zero_grad(set_to_none=True)

        metrics = eval_wm_full(model)
        knockouts: Dict[str, Any] = {}
        if arm in ("gauge_gdn_v_exp", "gauge_gdn_rolesplit_exp"):
            u1_axes = fit_u1_axes(model)
            for ko_name in ("abelianize_rank1", "zero_gauge"):
                model.set_knockout(ko_name, u1_axes if ko_name == "abelianize_rank1" else None)
                ko_m = eval_wm_full(model, splits=["ood_L128", "commutator_L64", "closed_loop_L128"])
                knockouts[f"KO_{ko_name}"] = {k: v["psnr"] for k, v in ko_m.items()}
            model.set_knockout(None)

        el = round(time.time() - t_a, 1)
        print(
            f"  [Phase 2 s{seed}] {arm:24s} ({el:5.1f}s, nan={n_nan}) | "
            f"ID16={metrics['id_L16']['psnr']:.2f} | OOD64={metrics['ood_L64']['psnr']:.2f} | "
            f"OOD128={metrics['ood_L128']['psnr']:.2f} | OOD256={metrics['ood_L256']['psnr']:.2f} | "
            f"Comm64={metrics['commutator_L64']['psnr']:.2f} | Loop128={metrics['closed_loop_L128']['psnr']:.2f} dB",
            flush=True,
        )
        rec = {
            "arm": arm,
            "seed": int(seed),
            "params": n_params,
            "d_ff": int(model.d_ff),
            "steps": wm_steps,
            "n_nan": n_nan,
            "final_loss": round(last_loss, 4),
            "elapsed_s": el,
            "metrics": metrics,
            "knockouts": knockouts,
        }
        rec_p.write_text(json.dumps(rec))
        vol.commit()
        arms_out[arm] = rec
        del model, opt
        torch.cuda.empty_cache()

    elapsed_s = round(time.time() - t_start, 1)
    return {
        "seed": int(seed),
        "n_test_scenes": n_test,
        "scene_ids": scene_ids,
        "floors": floors if run_pose_baselines else {},
        "pose_baselines": pose_baselines,
        "arms": arms_out,
        "elapsed_s": elapsed_s,
        "est_cost_usd": round(elapsed_s * H100_RATE_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(seeds: str = "0,1,2", wm_steps: int = 3000) -> None:
    import numpy as np
    from gauge_seq.pose_baseline import scene_cluster_bootstrap_ci

    seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
    handles = [
        (sd, run_phase2_seed_h100.spawn(seed=sd, wm_steps=wm_steps, run_pose_baselines=(idx == 0)))
        for idx, sd in enumerate(seed_list)
    ]

    per_seed: Dict[str, Any] = {}
    total_cost = 0.0
    for sd, h in handles:
        r = h.get()
        per_seed[str(sd)] = r
        total_cost += float(r["est_cost_usd"])

    s0_key = str(seed_list[0])
    scene_ids = per_seed[s0_key]["scene_ids"]
    floors = per_seed[s0_key]["floors"]
    pose_baselines = per_seed[s0_key]["pose_baselines"]

    splits = ["id_L16", "ood_L64", "ood_L128", "ood_L256", "commutator_L64", "closed_loop_L128"]
    t_crit = 4.302652729911275
    summary: Dict[str, Any] = {}
    for arm in ("gdn_pure", "so2_gdn_v_graded", "so2_gdn_v_full", "gauge_gdn_v_exp", "gauge_gdn_rolesplit_exp"):
        arm_sum: Dict[str, Any] = {
            "params": per_seed[s0_key]["arms"][arm]["params"],
            "d_ff": per_seed[s0_key]["arms"][arm]["d_ff"],
        }
        for sp in splits:
            vals = [per_seed[str(sd)]["arms"][arm]["metrics"][sp]["psnr"] for sd in seed_list]
            arm_sum[sp] = {
                "mean": round(float(np.mean(vals)), 2),
                "sd": round(float(np.std(vals, ddof=1)), 2) if len(vals) > 1 else 0.0,
                "per_seed": vals,
            }
        summary[arm] = arm_sum

    # Dual uncertainty: 3-seed paired Student-t 95% CIs AND 40-scene cluster-paired bootstrap 95% CIs
    paired_seed_cis: Dict[str, Any] = {}
    scene_boot_cis: Dict[str, Any] = {}
    key_splits = ["id_L16", "ood_L64", "ood_L128", "ood_L256", "commutator_L64", "closed_loop_L128"]
    for lhs in ("gauge_gdn_v_exp", "gauge_gdn_rolesplit_exp"):
        for rhs in ("gdn_pure", "so2_gdn_v_graded", "so2_gdn_v_full"):
            tag = f"{lhs}_minus_{rhs}"
            paired_seed_cis[tag] = {}
            scene_boot_cis[tag] = {}
            for sp in key_splits:
                diffs = [
                    per_seed[str(sd)]["arms"][lhs]["metrics"][sp]["psnr"]
                    - per_seed[str(sd)]["arms"][rhs]["metrics"][sp]["psnr"]
                    for sd in seed_list
                ]
                m_d = float(np.mean(diffs))
                sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                hw = t_crit * sd_d / math.sqrt(len(diffs)) if len(diffs) == 3 else 0.0
                paired_seed_cis[tag][sp] = {
                    "mean": round(m_d, 2),
                    "ci95": [round(m_d - hw, 2), round(m_d + hw, 2)],
                    "per_seed": [round(x, 2) for x in diffs],
                }
                ep_a = np.mean([per_seed[str(sd)]["arms"][lhs]["metrics"][sp]["psnr_ep"] for sd in seed_list], axis=0)
                ep_b = np.mean([per_seed[str(sd)]["arms"][rhs]["metrics"][sp]["psnr_ep"] for sd in seed_list], axis=0)
                scene_boot_cis[tag][sp] = scene_cluster_bootstrap_ci(ep_a, ep_b, scene_ids)

    # Also compare SO(2) V-only vs plain GDN to quantify pure Abelian value-rotation effect!
    for lhs in ("so2_gdn_v_graded", "so2_gdn_v_full"):
        tag = f"{lhs}_minus_gdn_pure"
        scene_boot_cis[tag] = {}
        for sp in key_splits:
            ep_a = np.mean([per_seed[str(sd)]["arms"][lhs]["metrics"][sp]["psnr_ep"] for sd in seed_list], axis=0)
            ep_b = np.mean([per_seed[str(sd)]["arms"]["gdn_pure"]["metrics"][sp]["psnr_ep"] for sd in seed_list], axis=0)
            scene_boot_cis[tag][sp] = scene_cluster_bootstrap_ci(ep_a, ep_b, scene_ids)

    # Compare Gauge-GDN V-only vs explicit pose-indexed AE-latent retrieval
    for rhs in ("explicit_pose_latent_1nn", "explicit_pose_latent_knn"):
        tag = f"gauge_gdn_v_exp_minus_{rhs}"
        scene_boot_cis[tag] = {}
        for sp in key_splits:
            ep_a = np.mean([per_seed[str(sd)]["arms"]["gauge_gdn_v_exp"]["metrics"][sp]["psnr_ep"] for sd in seed_list], axis=0)
            ep_b = np.asarray(pose_baselines[rhs][sp]["psnr_ep"], dtype=np.float64)
            scene_boot_cis[tag][sp] = scene_cluster_bootstrap_ci(ep_a, ep_b, scene_ids)

    out = {
        "experiment": "Phase2_JMLR_Panorama_Geometric_Controls",
        "prereg": "PREREG_PHASE2_JMLR_CONTROLS.md",
        "seeds": seed_list,
        "wm_steps": wm_steps,
        "n_test_scenes": per_seed[s0_key]["n_test_scenes"],
        "floors": {k: {sp: {"psnr": v[sp]["psnr"]} for sp in splits} for k, v in floors.items()},
        "pose_baselines": {
            k: ({sp: {mk: mv for mk, mv in v[sp].items() if mk != "psnr_ep"} for sp in splits} if isinstance(v, dict) else v)
            for k, v in pose_baselines.items()
        },
        "summary": summary,
        "paired_seed_cis_df2": paired_seed_cis,
        "scene_cluster_bootstrap_cis_40scenes": scene_boot_cis,
        "per_seed_raw": per_seed,
        "total_est_cost_usd": round(total_cost, 4),
    }

    out_path = _REPO_DIR / "results" / "phase2_jmlr_panorama_controls.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"[Phase 2 JMLR Controls] DONE! Total est cost = ${total_cost:.3f} -> {out_path}", flush=True)
