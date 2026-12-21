# Python usage

For the final two-map model, see [TMASR-Net training, conversion and inference](jei/README.md). The examples below use the original backbone and generic training interface.

## Uncompressed backbone

```python
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", input_channels=60)
model.eval()
```

The input is `[batch, neighbours, height, width]`, with the complete target frame excluded. The output is `[batch, 1, height, width]`. The 60-neighbour configuration has 139,204 parameters; four neighbours give 123,076. The registry string is retained for compatibility with recorded experiments. Creating a model does not load trained weights.

`compact_di` and the `bf*_d*_...` variants below are full-resolution architectural controls. They do not create the mean-anchored sub-pixel TMASR-Net. The four-neighbour TIFF examples use the uncompressed backbone with the reusable dataset, trainer and inference interfaces; they are not a reproduction of every published experiment.

## Other registered U-Net controls

Use one of the registered study variants:

```python
from deepinterpolation_improve.models import create_model_variant

model = create_model_variant(
    "bf8_d3_ghost",
    input_channels=4,
    output_channels=1,
)
```

Use `compact_di` for the compact standard-block configuration:

```python
model = create_model_variant("compact_di", input_channels=4)
```

The lower-level `create_model` API remains available when a custom width, depth
or block configuration is required:

```python
from deepinterpolation_improve.models import create_model

model = create_model(
    "unet_single_1024",
    {
        "input_channels": 4,
        "output_channels": 1,
        "base_features": 12,
        "depth": 3,
        "block_type": "standard",
    },
)
```

## Training on a TIFF movie

The input TIFF is expected to contain a `[time, height, width]` sequence.

```python
from pathlib import Path

from deepinterpolation_improve.config import TrainingConfig, WindowSpec
from deepinterpolation_improve.data import SingleTifDataset
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant
from deepinterpolation_improve.training import Trainer

movie_path = Path("path/to/movie.tif")
window = WindowSpec(pre_frame=2, post_frame=2, pre_post_omission=0)

train_data = SingleTifDataset(
    movie_path,
    window=window,
    start_frame=0,
    end_frame=799,
    normalization_frames=slice(0, 800),
    randomize=True,
    seed=7,
)
validation_data = SingleTifDataset(
    movie_path,
    window=window,
    start_frame=804,
    end_frame=999,
    randomize=False,
    **train_data.normalization_dict(),
)

model = create_variant("paper_subpixel_b8d3_mse", train_data.input_shape[0])
config = TrainingConfig(
    output_dir=Path("outputs/my_run"),
    run_uid="my_run",
    model_name="paper_subpixel_b8d3_mse",
    loss="mean_squared_error",
    batch_size=4,
    epochs=75,
    learning_rate=1e-3,
    scheduler_step_size=25,
    scheduler_gamma=0.5,
    device="cuda",
    seed=7,
)

Trainer(model, train_data, validation_data, config).fit()
```

The inclusive centre bounds above leave enough room for disjoint input
windows. The normalization slice uses half-open Python indexing and draws
its first 800 frames from training only. Validation reuses those statistics.
Choose a separate source interval to report independent test scores.

## Resuming training

Create the same model and dataset configuration, then point `resume_from` to a
checkpoint:

```python
from dataclasses import replace

config = replace(
    config,
    epochs=100,
    resume_from=Path("outputs/my_run/checkpoint.pt"),
)
```

The checkpoint stores the model, optimizer, scheduler, AMP scaler and random
states needed by the trainer.

## Inference

```python
from pathlib import Path

import torch

from deepinterpolation_improve.inference import InferenceRunner
from deepinterpolation_improve.experiments.paper_evidence_v1.models import create_variant

model = create_variant("paper_subpixel_b8d3_mse", validation_data.input_shape[0])
checkpoint = torch.load(
    "outputs/my_run/best.pt",
    map_location="cpu",
    weights_only=False,
)
model.load_state_dict(checkpoint["model_state"])

InferenceRunner(
    model,
    validation_data,
    output_file=Path("outputs/my_run/predictions.h5"),
    batch_size=4,
    device="cpu",
    manifest_path=Path("outputs/my_run/manifest.json"),
).run()
```

Inference uses an ordered copy of the dataset by default and stores both
predictions and source frame indices. The data retain the model's units. For a
normalized single movie, the `data` attributes include the mean and standard
deviation used for normalization. For JSON-indexed collections, pair
`recording_id` with `frame_index` to identify a source frame. The per-row
`normalization_mean` and `normalization_std` map estimates back to source
units as `prediction * std + mean`. Manifest validation checks the window
and input shape.

## Supported data adapters

The source package includes adapters for:

- in-memory NumPy arrays;
- single and multiple TIFF movies;
- optical-physiology HDF5 movies;
- electrophysiology binary data;
- Neurofinder directory layouts;
- NIfTI fMRI volumes;
- JSON-indexed movie collections;
- synthetic calcium-like sequences.

No raw recording is distributed in this repository. The `evidence/` directory
contains only repository-authored aggregate, run-level or frame-level metrics,
metadata and rendered figures. Users remain responsible for checking the
licence and citation requirements of external datasets.
