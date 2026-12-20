from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import pytest
import torch

from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
from deepinterpolation_improve.experiments.paper_evidence_v1.subpixel_deployment import SubpixelDeployment
from deepinterpolation_improve.tmasr import TMASRNet


def test_conversion_preserves_bias_and_projects_folded_weights():
    trained = create_variant("paper_subpixel_b8d3_mse", 60)
    folded = SubpixelDeployment(trained, fold_first=True)
    model = TMASRNet(trained)
    old = folded.trunk.encoder[0].layers[0]
    new = model.trunk.encoder[0].layers[0]
    assert sum(p.numel() for p in model.parameters()) == 122500
    assert sum(b.numel() for b in model.buffers()) == 151
    assert trained.residual_model.encoder[0].layers[0].in_channels == 240
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    torch.testing.assert_close(model.basis @ model.basis.T, torch.eye(2))
    torch.testing.assert_close(model.basis[0], torch.full((60,), 60**-0.5))
    torch.testing.assert_close(new.bias, old.bias)
    # A stack in the retained temporal subspace must give the same first-layer output.
    maps = torch.randn(2, 2, 20, 24)
    x = torch.einsum("kc,bkhw->bchw", model.basis, maps)
    torch.testing.assert_close(new(maps), old(x), atol=2e-6, rtol=1e-5)


def test_signed_update_and_window():
    # The untrained output head is zero. Constant fields survive Gaussian smoothing.
    model = TMASRNet(create_variant("paper_subpixel_b8d3_mse", 60))
    x = torch.zeros(3, 60, 20, 22)
    x[0, 24] = 1
    x[1, 35] = -1
    x[2, 23] = 1
    mean = torch.tensor([1., -1., 1.]) / 60
    local = torch.tensor([6., -6., 0.]) / 112
    expected = (mean + 0.25 * (local - mean))[:, None, None, None]
    torch.testing.assert_close(model(x), expected.expand(3, 1, 20, 22))
    with pytest.raises(ValueError):
        TMASRNet(create_variant("paper_subpixel_b8d3_mse", 4))


def test_update_stops_at_saturation_and_caps_opposite_residual():
    model = TMASRNet(create_variant("paper_subpixel_b8d3_mse", 60))
    model.trunk.output.bias.fill_(1)
    x = torch.zeros(2, 60, 16, 16)
    x[0, 24:36] = 1
    x[1, 24:36] = -1
    # U = +/-0.8 and V = 1. The clipped increments are 0 and -0.2.
    expected = torch.tensor([1.2, 0.6])[:, None, None, None]
    torch.testing.assert_close(model(x), expected.expand(2, 1, 16, 16))


def test_movie_cli_excludes_centre_and_handles_last_batch(tmp_path):
    root = Path(__file__).resolve().parents[2]
    model = create_variant("paper_subpixel_b8d3_mse", 60)
    torch.save({"model": model.state_dict()}, tmp_path / "best.pt")
    movie = np.zeros((63, 16, 18), dtype=np.float32)
    movie[31] = 10
    np.save(tmp_path / "clip.npy", movie)
    np.save(tmp_path / "prefix.npy", np.repeat(movie, 2, axis=0))
    subprocess.run(
        [sys.executable, str(root / "scripts/denoise_tmasr.py"), "best.pt", "clip.npy",
         "output.npy", "--prefix", "prefix.npy", "--batch-size", "2"],
        cwd=tmp_path, check=True,
        env=dict(os.environ, PYTHONPATH=str(root / "src"), OMP_NUM_THREADS="1"),
    )
    output = np.load(tmp_path / "output.npy")
    assert output.shape == (3, 16, 18)
    np.testing.assert_allclose(output[1], 0, atol=1e-6)
    np.testing.assert_allclose(output[0], output[2], atol=1e-6)
    assert output[0].min() > 0
