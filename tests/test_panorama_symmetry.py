"""Unit tests verifying zero input-skip asymmetry, causality, and param parity in SymmetricPanoramaWorldModel."""

from __future__ import annotations

import pytest
import torch

from gauge_seq.panorama_symmetric import SymmetricPanoramaWorldModel


def test_all_8_panorama_arms_strict_param_parity():
    counts = {}
    for arm in SymmetricPanoramaWorldModel.ALL_ARMS:
        m = SymmetricPanoramaWorldModel(
            arm=arm,
            latent_dim=512,
            d_model=512,
            n_heads=8,
            n_layers=4,
            base_d_ff=1360,
            input_mode="symmetric_residual",
        )
        assert m.d_ff % 16 == 0
        counts[arm] = m.count_parameters()
    ref = counts["gdn_pure"]
    for arm, c in counts.items():
        rel = abs(c - ref) / ref
        assert rel < 0.005, f"{arm} param spread {rel:.4%} exceeds 0.5%"


@pytest.mark.parametrize("arm", SymmetricPanoramaWorldModel.ALL_ARMS)
def test_symmetric_residual_ignores_x_embed_bypass_in_deep_layers(arm: str):
    """Prove `symmetric_residual` blocks never read raw `x_embed` (closing the v1.1 skip asymmetry)."""
    torch.manual_seed(0)
    m = SymmetricPanoramaWorldModel(
        arm=arm, latent_dim=64, d_model=64, n_heads=4, n_layers=3, base_d_ff=160, input_mode="symmetric_residual"
    ).eval()
    x = torch.randn(2, 10, 64)
    fake_embed_a = torch.randn(2, 10, 64)
    fake_embed_b = fake_embed_a + 100.0
    with torch.no_grad():
        # Passing radically different x_embed to layer 1 must change output by EXACT 0.0
        y_a = m.blocks[1](x, x_embed=fake_embed_a, use_fla=False)
        y_b = m.blocks[1](x, x_embed=fake_embed_b, use_fla=False)
    assert (y_a - y_b).abs().max().item() == 0.0


@pytest.mark.parametrize("arm", SymmetricPanoramaWorldModel.ALL_ARMS)
def test_panorama_exact_causality_and_zero_dead_gradients(arm: str):
    torch.manual_seed(3)
    m = SymmetricPanoramaWorldModel(
        arm=arm, latent_dim=64, d_model=64, n_heads=4, n_layers=2, base_d_ff=160, input_mode="symmetric_residual"
    )
    z1 = torch.randn(2, 10, 64)
    is_obs = torch.zeros(2, 10)
    is_obs[:, :4] = 1.0
    dw1 = torch.randn(2, 10, 3) * 0.3

    z2, dw2 = z1.clone(), dw1.clone()
    z2[:, 6:] += 3.0
    dw2[:, 6:] += 2.0

    m.eval()
    with torch.no_grad():
        y1 = m(z1, is_obs, dw1, use_fla=False)
        y2 = m(z2, is_obs, dw2, use_fla=False)
    assert (y1[:, :6] - y2[:, :6]).abs().max().item() == 0.0

    # Blind-rollout GT-leak check: perturbing z_obs on is_obs == 0 tokens must produce EXACT 0.0 change everywhere
    z_blind = z1.clone()
    z_blind[:, 4:] += 99.0
    with torch.no_grad():
        y_blind = m(z_blind, is_obs, dw1, use_fla=False)
    assert (y1 - y_blind).abs().max().item() == 0.0

    m.train()
    loss = m(z1, is_obs, dw1, use_fla=False).pow(2).mean()
    loss.backward()
    for name, p in m.named_parameters():
        assert p.grad is not None and p.grad.abs().max().item() > 0.0, f"Dead gradient in {arm}: {name}"
