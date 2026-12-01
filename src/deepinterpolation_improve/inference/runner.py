from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from deepinterpolation_improve.config import WindowSpec
from deepinterpolation_improve.data.windowing import input_offsets
from deepinterpolation_improve.manifest import load_manifest, validate_manifest_for_dataset


class InferenceRunner:
    def __init__(
        self,
        model,
        dataset,
        output_file: str | Path,
        batch_size: int = 8,
        device: str = "cpu",
        manifest_path: str | Path | None = None,
        enforce_ordered: bool = True,
    ):
        self.model = model
        self.dataset = dataset.ordered_copy() if enforce_ordered and hasattr(dataset, "ordered_copy") else dataset
        self.output_file = Path(output_file)
        self.batch_size = batch_size
        self.device = torch.device(device)
        self.manifest_path = Path(manifest_path) if manifest_path is not None else None
        self.model.to(self.device)

    def run(self) -> Path:
        if self.manifest_path is not None:
            validate_manifest_for_dataset(load_manifest(self.manifest_path), self.dataset)
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.output_file.parent) as staging:
            staged_file = Path(staging) / self.output_file.name
            self._write_predictions(staged_file)
            staged_file.replace(self.output_file)
        return self.output_file

    def _write_predictions(self, staged_file: Path) -> None:
        loader = DataLoader(self.dataset, batch_size=self.batch_size, shuffle=False)
        output_shape = (len(self.dataset), *self.dataset.target_shape[1:])
        written = 0
        self.model.eval()
        with h5py.File(staged_file, "w") as handle:
            data_out = handle.create_dataset("data", shape=output_shape, dtype="float32")
            frame_out = handle.create_dataset("frame_index", shape=(len(self.dataset),), dtype="int64")
            window = getattr(self.dataset, "window", None)
            if isinstance(window, WindowSpec):
                frame_out.attrs["input_offsets"] = input_offsets(window)
            normalize = getattr(self.dataset, "normalize", None)
            if normalize is not None:
                data_out.attrs["units"] = "normalized" if normalize else "source"
                if normalize and hasattr(self.dataset, "normalization_dict"):
                    data_out.attrs.update(self.dataset.normalization_dict())
            recording_out = None
            with torch.no_grad():
                for batch in tqdm(loader, leave=False):
                    inputs = batch["input"].to(self.device, dtype=torch.float32)
                    predictions = self.model(inputs).detach().cpu().numpy()
                    predictions = np.squeeze(predictions, axis=1)
                    local_size = predictions.shape[0]
                    rows = slice(written, written + local_size)
                    data_out[rows] = predictions
                    frame_out[rows] = batch["frame_index"].numpy()
                    if {"recording_id", "normalization_mean", "normalization_std"} <= batch.keys():
                        if recording_out is None:
                            size = len(self.dataset)
                            recording_out = handle.create_dataset("recording_id", (size,), dtype=h5py.string_dtype())
                            mean_out = handle.create_dataset("normalization_mean", (size,), dtype="float64")
                            std_out = handle.create_dataset("normalization_std", (size,), dtype="float64")
                            data_out.attrs["units"] = "normalized"
                        recording_out[rows] = batch["recording_id"]
                        mean_out[rows] = batch["normalization_mean"].numpy()
                        std_out[rows] = batch["normalization_std"].numpy()
                    written += local_size
        if written != len(self.dataset):
            raise ValueError(f"Expected {len(self.dataset)} predictions, wrote {written}")
