"""Pre-Registered Modal H100 Closing Runner for Unit A (`PREREG_UNIFIED_V1.md`).

Two focused, budgeted experiments closing the empirical gaps before drafting the 10-page
unified `Gauge-RoPE + Gauge-GDN` flagship manuscript:
- `--exp decode` (`U1-G2`, < $0.50): Live H100 Triton `half_angle=True` parity vs `fp64` +
  exact `T=1` stateful autoregressive decode latency & allocated KV/state VRAM for `O(T)`
  `GaugeRoPELayer` vs `O(1)` `GaugeGDNLayer` (`d=2048, H=16, d_head=128`, `bf16`,
  `T_ctx in {1k, 4k, 16k, 64k}`, `B in {1, 8, 16, 32}`).
- `--exp panorama` (`U1-G1`, ~$3.50): Strictly symmetric 3-seed 360° panorama confirmation
  using `SymmetricPanoramaWorldModel(input_mode="symmetric_residual")` (zero `x_embed` skip bypass,
  half-angle `quat_exp` strictly `< 2.5 rad < pi`) + Seed-0 `symmetric_skip` baseline check on
  `gdn_pure` & `deltaproduct2_pure`, reusing cached `polyhaven_200_256x512.npy` and
  `ae_64x64_512d_n200_s2500.pt` from Modal Volume `gauge-gdn-panoramas`.

Usage:
    MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
      ../state-gated-rope/.venv/bin/modal run scripts/modal_closing_unit_a.py --exp decode
    MODAL_CONFIG_PATH=../state-gated-rope/.modal.toml \\
      ../state-gated-rope/.venv/bin/modal run scripts/modal_closing_unit_a.py --exp panorama --seeds 0,1,2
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

app = modal.App("gauge-seq-unit-a-closing")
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


@app.function(image=gpu_image, gpu="H100", timeout=1800)
def bench_decode_t1_h100() -> Dict[str, Any]:
    """Exp 2 (`PREREG_UNIFIED_V1.md` U1-G2): Half-angle Triton parity + exact `T=1` stateful decode on H100."""
    import torch
    from gauge_seq import GaugeGDNLayer, GaugeRoPELayer, fast_quat_act_so3, fast_quat_exp_scan, parallel_quat_scan, quat_act_so3, quat_exp

    device = torch.device("cuda")
    dtype = torch.bfloat16
    t0_all = time.time()

    # 1. Verify CUDA Triton half_angle=True forward + backward parity vs exact fp64
    torch.manual_seed(0)
    w64 = (torch.randn(2, 4, 512, 4, 3, device=device, dtype=torch.float64) * 0.4).requires_grad_(True)
    x64 = torch.randn(2, 4, 512, 16, device=device, dtype=torch.float64, requires_grad=True)
    g64 = parallel_quat_scan(quat_exp(w64, half_angle=True))
    y64 = quat_act_so3(g64, x64, conj=True)
    loss64 = (y64 * torch.sin(torch.arange(y64.numel(), device=device, dtype=torch.float64).view_as(y64))).sum()
    loss64.backward()

    w32 = w64.detach().float().requires_grad_(True)
    x32 = x64.detach().float().requires_grad_(True)
    g32 = fast_quat_exp_scan(w32, half_angle=True)
    y32 = fast_quat_act_so3(g32, x32, conj=True)
    loss32 = (y32 * torch.sin(torch.arange(y32.numel(), device=device, dtype=torch.float32).view_as(y32))).sum()
    loss32.backward()

    triton_parity = {
        "g_max_err": float((g32.double() - g64.detach()).abs().max().item()),
        "y_max_err": float((y32.double() - y64.detach()).abs().max().item()),
        "dw_rel_err": float((w32.grad.double() - w64.grad).norm().item() / w64.grad.norm().item()),
        "dx_rel_err": float((x32.grad.double() - x64.grad).norm().item() / x64.grad.norm().item()),
    }
    print(f"[Parity] half_angle=True Triton vs fp64 (T=512): {triton_parity}", flush=True)

    # 2. Exact T=1 stateful decode latency & allocated KV/state VRAM (d=2048, H=16, Dh=128, bf16)
    d_model, n_heads = 2048, 16
    n_layers_proj = 24
    torch.manual_seed(0)
    models = {
        "gauge_rope_qkv": GaugeRoPELayer(d_model, n_heads, n_vault_heads=4, covariant_v=True).to(device, dtype).eval(),
        "gauge_gdn_v_exp": GaugeGDNLayer(d_model, n_heads, mode="v_only").to(device, dtype).eval(),
        "gauge_gdn_rolesplit": GaugeGDNLayer(d_model, n_heads, mode="rolesplit").to(device, dtype).eval(),
        "gdn_plain": GaugeGDNLayer(d_model, n_heads, mode="plain").to(device, dtype).eval(),
    }

    rows: List[Dict[str, Any]] = []
    for B in (1, 8, 16, 32):
        for T_ctx in (1024, 4096, 16384, 65536):
            x_1 = torch.randn(B, 1, d_model, device=device, dtype=dtype)
            for name, layer in models.items():
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                try:
                    with torch.no_grad():
                        if isinstance(layer, GaugeRoPELayer):
                            cache = layer.allocate_cache(B, T_ctx + 8, device, dtype)
                            cache.k_cache[:, :, :T_ctx, :].normal_()
                            cache.v_cache[:, :, :T_ctx, :].normal_()
                            cache.length = T_ctx
                            state_mb_1l = cache.allocated_bytes() / (1024.0 * 1024.0)
                            for _ in range(5):
                                cache.length = T_ctx
                                layer.step_decode(x_1, cache)
                            torch.cuda.synchronize()
                            n_rep = 25
                            ts = time.perf_counter()
                            for _ in range(n_rep):
                                cache.length = T_ctx
                                layer.step_decode(x_1, cache)
                            torch.cuda.synchronize()
                            ms = (time.perf_counter() - ts) * 1000.0 / n_rep
                            del cache
                        else:
                            state = layer.allocate_state(B, device, dtype)
                            state_mb_1l = state.allocated_bytes() / (1024.0 * 1024.0)
                            for _ in range(5):
                                layer.step_decode(x_1, state)
                            torch.cuda.synchronize()
                            n_rep = 25
                            ts = time.perf_counter()
                            for _ in range(n_rep):
                                layer.step_decode(x_1, state)
                            torch.cuda.synchronize()
                            ms = (time.perf_counter() - ts) * 1000.0 / n_rep
                            del state
                    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                    row = {
                        "arm": name,
                        "B": B,
                        "T_ctx": T_ctx,
                        "ms_per_tok_1l": round(ms, 4),
                        "tok_per_s_1l": round(B * 1000.0 / ms, 1),
                        "state_mb_1l": round(state_mb_1l, 2),
                        "state_gb_24l_proj": round(state_mb_1l * n_layers_proj / 1024.0, 3),
                        "peak_mb_1l": round(peak_mb, 2),
                        "oom": False,
                    }
                    rows.append(row)
                    print(
                        f"  B={B:2d} T={T_ctx:5d} | {name:20s} | {ms:7.3f} ms/tok ({row['tok_per_s_1l']:8.1f} tok/s) | "
                        f"state_1L={state_mb_1l:7.2f} MB (24L={row['state_gb_24l_proj']:6.3f} GB)",
                        flush=True,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rows.append({"arm": name, "B": B, "T_ctx": T_ctx, "oom": True})
                    print(f"  B={B:2d} T={T_ctx:5d} | {name:20s} | OOM", flush=True)

    elapsed_s = round(time.time() - t0_all, 1)
    return {
        "experiment": "U1-G2_t1_decode_h100",
        "d_model": d_model,
        "n_heads": n_heads,
        "d_head": d_model // n_heads,
        "triton_half_angle_parity": triton_parity,
        "elapsed_s": elapsed_s,
        "est_cost_usd": round(elapsed_s * H100_RATE_PER_SEC, 4),
        "rows": rows,
    }


@app.function(image=gpu_image, gpu="H100", volumes={VOL_MOUNT: vol}, timeout=5400)
def run_symmetric_panorama_h100(
    seeds: List[int],
    wm_steps: int = 3000,
    batch_size: int = 32,
    run_skip_sensitivity: bool = True,
) -> Dict[str, Any]:
    """Exp 1 (`PREREG_UNIFIED_V1.md` U1-G1): Strictly symmetric 3-seed 360° panorama confirmation."""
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

    device = torch.device("cuda")
    t_start = time.time()
    vol.reload()

    npy_path = Path(VOL_MOUNT) / "polyhaven_200_256x512.npy"
    meta_path = Path(VOL_MOUNT) / "polyhaven_200_256x512_meta.json"
    ae_ckpt = Path(VOL_MOUNT) / "ae_64x64_512d_n200_s2500.pt"
    assert npy_path.exists() and meta_path.exists() and ae_ckpt.exists(), (
        f"Missing cached Poly Haven data or AE on volume {VOL_NAME}!"
    )

    meta = json.loads(meta_path.read_text())
    arr = np.load(npy_path)
    n_train = int(meta["n_train"])
    panos_gpu = torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32) / 255.0
    train_panos = panos_gpu[:n_train]
    test_panos = panos_gpu[n_train:]
    base_rays = make_pinhole_rays(img_size=64, fov_deg=90.0, device=device)

    ae = PanoramaAutoencoder(latent_dim=512).to(device)
    ae.load_state_dict(torch.load(ae_ckpt, map_location=device))
    ae.eval()
    for p in ae.parameters():
        p.requires_grad_(False)

    # Identical latent normalization stats (seeded deterministically)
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

    # Identical 6-split 128-episode unseen evaluation suite
    eval_specs = [
        ("id_L16", 20, 16, "random"),
        ("ood_L64", 20, 64, "random"),
        ("ood_L128", 20, 128, "random"),
        ("ood_L256", 20, 256, "random"),
        ("commutator_L64", 20, 64, "commutator_loop"),
        ("closed_loop_L128", 20, 128, "closed_loop_return"),
    ]
    n_eval_ep = 128
    eval_cache: Dict[str, Tuple[Any, torch.Tensor, torch.Tensor]] = {}
    floors: Dict[str, Dict[str, Any]] = {"AE_ORACLE": {}, "MEAN_PREFIX": {}}
    eval_rng = np.random.default_rng(20261229)
    for name, n_pref, n_roll, mode in eval_specs:
        ep = generate_panorama_trajectories(n_eval_ep, n_prefix=n_pref, n_rollout=n_roll, rng=eval_rng, mode=mode, device=device)
        p_idx = torch.arange(n_eval_ep, device=device) % len(test_panos)
        gt_views = render_pinhole_views(test_panos[p_idx], ep.R_c2w, base_rays)
        z_gt = encode_norm(gt_views)
        eval_cache[name] = (ep, gt_views, z_gt)
        mask = ep.eval_mask
        gt_sel, z_sel = gt_views[mask], z_gt[mask]
        floors["AE_ORACLE"][name] = {"psnr": round(compute_psnr(decode_denorm(z_sel), gt_sel), 2)}
        z_mp = z_gt[:, ep.prefix_obs_idx].mean(dim=1, keepdim=True).expand_as(z_gt)[mask]
        floors["MEAN_PREFIX"][name] = {"psnr": round(compute_psnr(decode_denorm(z_mp), gt_sel), 2)}

    @torch.no_grad()
    def eval_wm(model: SymmetricPanoramaWorldModel, splits: Optional[List[str]] = None) -> Dict[str, Any]:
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
            zp_sel, zg_sel, gt_sel = z_pred[mask], z_gt[mask], gt_views[mask]
            img_pred = decode_denorm(zp_sel)
            res[name] = {
                "psnr": round(compute_psnr(img_pred, gt_sel), 2),
                "ssim": round(compute_ssim_simple(img_pred, gt_sel), 4),
                "cos": round(float(F.cosine_similarity(zp_sel, zg_sel, dim=-1).mean().item()), 4),
            }
        return res

    @torch.no_grad()
    def fit_u1_axes(model: SymmetricPanoramaWorldModel) -> List[object]:
        ep, _, z_gt = eval_cache["ood_L64"]
        model.eval()
        model.set_knockout(None)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _ = model(z_gt[:16], ep.is_obs[:16], ep.d_omega[:16], use_fla=True)
        layer_omegas = model.collect_last_omegas()
        out_axes: List[object] = []
        for om_dict in layer_omegas:
            if not om_dict:
                out_axes.append(None)
                continue
            if "na" in om_dict:
                w = om_dict["na"].float()
                _, H_, _, B4_, _ = w.shape
                u1 = torch.zeros(1, H_, 1, B4_, 3, device=device)
                for hi in range(H_):
                    for bi in range(B4_):
                        _, _, vh = torch.linalg.svd(w[:, hi, :, bi, :].reshape(-1, 3), full_matrices=False)
                        u1[0, hi, 0, bi] = vh[0]
                out_axes.append(u1)
            else:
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

    def _train_one(arm: str, seed: int, input_mode: str) -> Dict[str, Any]:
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
            input_mode=input_mode,
            window_size=24,
        ).to(device)
        n_params = model.count_parameters()
        opt = torch.optim.AdamW(model.build_param_groups(weight_decay=1e-2), lr=1.0e-3)
        warmup = max(100, wm_steps // 15)
        lr_max, lr_min = 1.0e-3, 5.0e-5
        last_loss = 0.0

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
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())

        metrics = eval_wm(model)
        ko_arms = {"gauge_gdn_qk_exp", "gauge_gdn_v_exp", "gauge_gdn_rolesplit_exp", "gauge_rope_exp"}
        knockouts: Dict[str, Any] = {}
        if arm in ko_arms:
            u1_axes = fit_u1_axes(model)
            for ko_name in ("abelianize_rank1", "zero_gauge"):
                model.set_knockout(ko_name, u1_axes if ko_name == "abelianize_rank1" else None)
                ko_m = eval_wm(model, splits=["ood_L128", "commutator_L64", "closed_loop_L128"])
                knockouts[f"KO_{ko_name}"] = {k: v["psnr"] for k, v in ko_m.items()}
            model.set_knockout(None)

        el = round(time.time() - t_a, 1)
        print(
            f"  DONE [{input_mode:18s}] {arm:24s} s{seed} ({el:5.1f}s) | "
            f"ID16={metrics['id_L16']['psnr']:.2f} | OOD128={metrics['ood_L128']['psnr']:.2f} | "
            f"OOD256={metrics['ood_L256']['psnr']:.2f} | Comm64={metrics['commutator_L64']['psnr']:.2f} | "
            f"Loop128={metrics['closed_loop_L128']['psnr']:.2f} dB | KO={knockouts}",
            flush=True,
        )
        del model, opt
        torch.cuda.empty_cache()
        return {
            "arm": arm,
            "seed": int(seed),
            "input_mode": input_mode,
            "params": n_params,
            "d_ff": int(SymmetricPanoramaWorldModel(arm=arm, input_mode=input_mode).d_ff),
            "steps": wm_steps,
            "final_loss": round(last_loss, 4),
            "elapsed_s": el,
            "metrics": metrics,
            "knockouts": knockouts,
        }

    # Cache dir on volume for crash safety
    out_dir = Path(VOL_MOUNT) / f"unified_u1g1_s{wm_steps}"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs: List[Dict[str, Any]] = []
    for seed in seeds:
        for arm in SymmetricPanoramaWorldModel.ALL_ARMS:
            rec_path = out_dir / f"symmetric_residual_{arm}_s{seed}.json"
            if rec_path.exists():
                rec = json.loads(rec_path.read_text())
                print(f"  CACHE HIT symmetric_residual {arm} s{seed}", flush=True)
            else:
                rec = _train_one(arm, seed, "symmetric_residual")
                rec_path.write_text(json.dumps(rec, indent=2))
                vol.commit()
            runs.append(rec)

    skip_runs: List[Dict[str, Any]] = []
    if run_skip_sensitivity:
        for arm in ("gdn_pure", "deltaproduct2_pure"):
            rec_path = out_dir / f"symmetric_skip_{arm}_s0.json"
            if rec_path.exists():
                rec = json.loads(rec_path.read_text())
            else:
                rec = _train_one(arm, 0, "symmetric_skip")
                rec_path.write_text(json.dumps(rec, indent=2))
                vol.commit()
            skip_runs.append(rec)

    # Compute exact 3-seed means, SDs, and paired df=2 Student-t 95% CIs (t_crit = 4.30265)
    t_crit = 4.302652729911275
    summary: Dict[str, Any] = {}
    splits = [s[0] for s in eval_specs]
    by_arm: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in runs:
        by_arm.setdefault(r["arm"], {})[r["seed"]] = r
    for arm, sdict in by_arm.items():
        s_sorted = sorted(sdict.keys())
        arm_sum: Dict[str, Any] = {"seeds": s_sorted}
        for sp in splits:
            vals = [sdict[s]["metrics"][sp]["psnr"] for s in s_sorted]
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            arm_sum[sp] = {"mean": round(mean_v, 2), "sd": round(sd_v, 2), "per_seed": vals}
        if "KO_abelianize_rank1" in sdict[s_sorted[0]]["knockouts"]:
            arm_sum["I2b_drop"] = {}
            for sp in ("ood_L128", "commutator_L64", "closed_loop_L128"):
                diffs = [sdict[s]["knockouts"]["KO_abelianize_rank1"][sp] - sdict[s]["metrics"][sp]["psnr"] for s in s_sorted]
                m_d = float(np.mean(diffs))
                sd_d = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                hw = t_crit * sd_d / math.sqrt(len(diffs)) if len(diffs) == 3 else 0.0
                arm_sum["I2b_drop"][sp] = {
                    "mean": round(m_d, 2),
                    "ci95": [round(m_d - hw, 2), round(m_d + hw, 2)],
                    "per_seed": [round(x, 2) for x in diffs],
                }
        summary[arm] = arm_sum

    paired_cis: Dict[str, Any] = {}
    if len(seeds) == 3:
        for base in ("gdn_pure", "deltaproduct2_pure", "sfda_abelian_qk", "gauge_gdn_qk_exp", "gauge_gdn_rolesplit_exp"):
            paired_cis[f"v_exp_minus_{base}"] = {}
            for sp in ("ood_L128", "ood_L256", "commutator_L64", "closed_loop_L128"):
                diffs = [
                    by_arm["gauge_gdn_v_exp"][s]["metrics"][sp]["psnr"] - by_arm[base][s]["metrics"][sp]["psnr"]
                    for s in sorted(seeds)
                ]
                m_d = float(np.mean(diffs))
                sd_d = float(np.std(diffs, ddof=1))
                hw = t_crit * sd_d / math.sqrt(3.0)
                paired_cis[f"v_exp_minus_{base}"][sp] = {
                    "mean": round(m_d, 2),
                    "ci95": [round(m_d - hw, 2), round(m_d + hw, 2)],
                    "per_seed": [round(x, 2) for x in diffs],
                }

    elapsed_s = round(time.time() - t_start, 1)
    return {
        "experiment": "U1-G1_symmetric_panorama_h100",
        "input_mode": "symmetric_residual",
        "half_angle_quat_exp": True,
        "seeds": seeds,
        "wm_steps": wm_steps,
        "floors": floors,
        "summary": summary,
        "paired_cis_df2": paired_cis,
        "runs": runs,
        "symmetric_skip_sensitivity_s0": skip_runs,
        "elapsed_s": elapsed_s,
        "est_cost_usd": round(elapsed_s * H100_RATE_PER_SEC, 4),
    }


@app.local_entrypoint()
def main(exp: str = "decode", seeds: str = "0,1,2", wm_steps: int = 3000) -> None:
    out_dir = _REPO_DIR / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    if exp == "decode":
        res = bench_decode_t1_h100.remote()
        out = out_dir / "u1_g2_t1_decode_h100.json"
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved {out} ({res['elapsed_s']}s, ~${res['est_cost_usd']:.3f})")
    elif exp == "panorama":
        seed_list = [int(x.strip()) for x in seeds.split(",") if x.strip()]
        res = run_symmetric_panorama_h100.remote(seeds=seed_list, wm_steps=wm_steps, run_skip_sensitivity=True)
        out = out_dir / "u1_g1_symmetric_panorama_h100.json"
        out.write_text(json.dumps(res, indent=2) + "\n")
        print(f"Saved {out} ({res['elapsed_s']}s, ~${res['est_cost_usd']:.3f})")
    else:
        raise ValueError(f"Unsupported exp={exp}; use 'decode' or 'panorama'")
