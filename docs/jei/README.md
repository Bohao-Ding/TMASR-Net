# Reproducing two-map TMASR-Net

[Architecture](architecture_tmasr.png) · [Model implementation](../../src/deepinterpolation_improve/tmasr.py) · [Inference script](../../scripts/denoise_tmasr.py) · [Tests](../../tests/paper_evidence_v1/test_tmasr.py)

Run from the repository root after installing PyTorch 2.8+ and `python -m pip install -e .`. Use a low-signal NumPy array of shape [time, height, width] with even spatial dimensions of at least 16 pixels. Keep the original frame order. Neither the model nor the conversion uses a high-signal reference.

## 1. Obtain a 60-neighbour checkpoint

Skip training if you have a `best.pt` produced by [the window study](../../scripts/run_spectral_windows.py) under `artifacts/spectral_evidence_20261127/windows/<recording>/training/w30/TMASR/<seed>/`. The checkpoint key is `model`. The four-neighbour control and generic Trainer checkpoints use different inputs or formats.

To fit one backbone from a low-signal movie on CUDA, use the same training functions as the window study. Install `python -m pip install -e ".[calcium]"`. Use a fresh output directory per recording and seed. The trainer reuses completed runs.

```python
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "scripts")
from cuda_supplement_common import initialise, train_model
from run_spectral_windows import MatchedCentres, architecture

initialise()
movie = np.load("movie.npy", mmap_mode="r")
assert len(movie) >= 1200
mean, std = float(movie[:100].mean()), float(movie[:100].std())
training = MatchedCentres(movie[:900], mean, std, 30)
validation = MatchedCentres(movie[900:1200], mean, std, 30)
train_model("TMASR", 0, training, validation, 50, Path("artifacts/example/seed0"),
            factory=lambda: architecture("TMASR", 30))
```

The target is the withheld noisy frame. Eligible centres are [30, 870) and [930, 1170). Training uses MSE, batch size 4, Adam at 0.001 and a learning-rate halving every 16 epochs. Select the lowest noisy validation MSE. The paper uses seeds 0, 1 and 2. Keep test frames separate.

## 2. Convert and reconstruct

```sh
python scripts/denoise_tmasr.py artifacts/example/seed0/best.pt movie.npy denoised.npy --device cuda --batch-size 4
```

The [runner](../../scripts/denoise_tmasr.py) defaults to CPU. It converts on CPU, standardizes the input using the first 100 frames and writes float32 estimates in the original units. Output index i corresponds to source frame i + 30. The first and last 30 frames lack a full window. Provide at least 100 frames for normalization, with finite intensities and nonzero variance. For an excerpt, pass `--prefix original_low.npy` from the same recording with the same spatial crop. The excerpt must contain at least 61 frames. Choose an output path that does not already exist.

For use with an existing PyTorch model:

```python
import torch
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
from deepinterpolation_improve.tmasr import TMASRNet

trained = create_variant("paper_subpixel_b8d3_mse", input_channels=60)
trained.load_state_dict(torch.load("best.pt", map_location="cpu", weights_only=True)["model"])
model = TMASRNet(trained)
# x is a standardized float32 CPU tensor [batch, 60, height, width].
# Order the offsets as -30,...,-1,+1,...,+30.
with torch.inference_mode():
    prediction = model(x)  # [batch, 1, height, width]
```

[Conversion](../../src/deepinterpolation_improve/tmasr.py) folds pixel unshuffle into the first convolution and reshapes its weights into a 60 × 288 matrix. The two projections are the unit mean direction and the leading left singular vector after column centring. The projected kernels retain the original bias. All later weights are copied. No fine-tuning is required.

The unscaled mean M anchors the output. For the residual r, the update uses the nearest six observations on each side with weights [6, 10, 12, 12, 10, 6] / 112 per side. Let H be this weighted sum and G a separable 19-tap Gaussian (sigma 3 pixels, reflection padding). With U = G(H − M), the final estimate is M + r + 0.25 × clip(U − G(r), min(0, U), max(0, U)).

## 3. Check the result

- Run `python -m pip install -e ".[test]"` and `python -m pytest -q tests/paper_evidence_v1/test_tmasr.py` for synthetic checks without downloads.
- The converted model has 122,500 network parameters and 151 fixed coefficients. At 490 × 490 pixels, spatial filtering, projection and adjustment cost 0.63635, 0.02881 and 0.02113 GMAC per output, respectively. These counts exclude the shared mean, elementwise operations and transfers.
- For the development comparison use low-signal frames [5650, 6450) to reconstruct [5680, 6420). For transfer use [330, 1130) to reconstruct [360, 1100). Use the first 100 frames of the destination recording for normalization. Apply both mouse sources to each mouse recording and the zebrafish source to the zebrafish recording without refitting. Average scores over seeds, then sources, then recordings. Sections S2 and S5 of the supplementary material describe optical calibration, spatial cropping and scoring.
- Development sources are [mouse](https://zenodo.org/records/6321543), [zebrafish](https://zenodo.org/records/6339707) and [fly](https://zenodo.org/records/6296555). Transfer sources are [mouse neurites](https://zenodo.org/records/6299076) and [multiregion zebrafish](https://zenodo.org/records/6293696). Obtain recordings from the providers under their licence terms.

The [archived reproduction guide](../../archive/docs/calcium_imaging_reproduction.md) describes earlier experiments. Its timings apply to the uncompressed predictor. No recordings or trained weights are bundled.
