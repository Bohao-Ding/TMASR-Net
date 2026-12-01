import h5py
import json
import numpy as np
import pytest
import torch

from deepinterpolation_improve.config import WindowSpec
from deepinterpolation_improve.data import ArrayTemporalDataset, MovieJSONDataset
from deepinterpolation_improve.inference import InferenceRunner
from deepinterpolation_improve.models import create_model


def test_inference_writes_sorted_frame_indices_even_when_dataset_is_randomized(tmp_path, make_movie):
    dataset = ArrayTemporalDataset(
        make_movie(frames=10, height=8, width=7),
        window=WindowSpec(pre_frame=1, post_frame=1),
        start_frame=0,
        end_frame=-1,
        randomize=True,
        seed=13,
        normalize=True,
    )
    model = create_model("unet_single_1024", {"input_channels": 2, "base_features": 2, "depth": 2})
    output_file = tmp_path / "ordered.h5"

    InferenceRunner(model, dataset, output_file, batch_size=3, device="cpu").run()

    with h5py.File(output_file, "r") as handle:
        assert handle["frame_index"][:].tolist() == sorted(dataset.sample_indices.tolist())
        assert handle["frame_index"].attrs["input_offsets"].tolist() == [-1, 1]
        assert handle["data"].attrs["units"] == "normalized"
        assert handle["data"].attrs["mean"] == dataset.local_mean
        assert handle["data"].attrs["std"] == dataset.local_std


def test_movie_json_inference_also_forces_order(tmp_path):
    movie_dir = tmp_path / "movie"
    movie_dir.mkdir()
    with h5py.File(movie_dir / "custom.h5", "w") as handle:
        handle.create_dataset("data", data=np.arange(10 * 4 * 5, dtype=np.float32).reshape(10, 4, 5))
    other = tmp_path / "second"
    other.mkdir()
    with h5py.File(other / "custom.h5", "w") as handle:
        handle.create_dataset("data", data=np.arange(10 * 4 * 5, dtype=np.float32).reshape(10, 4, 5))
    json_path = tmp_path / "movies.json"
    json_path.write_text(
        json.dumps({"a": {"path": str(movie_dir), "frames": [3, 4, 5, 6], "mean": 0.0, "std": 1.0},
                    "b": {"path": str(other), "frames": [3, 5], "mean": 15.0, "std": 2.0}}),
        encoding="utf-8",
    )
    dataset = MovieJSONDataset(
        json_path,
        window=WindowSpec(pre_frame=1, post_frame=1),
        candidate_filenames=["custom.h5"],
        randomize=True,
        seed=7,
    )
    model = create_model("unet_single_1024", {"input_channels": 2, "base_features": 2, "depth": 2})
    output_file = tmp_path / "movie_json.h5"

    InferenceRunner(model, dataset, output_file, batch_size=2, device="cpu").run()

    with h5py.File(output_file, "r") as handle:
        assert handle["frame_index"][:].tolist() == [3, 4, 5, 6, 3, 5]
        assert handle["recording_id"].asstr()[:].tolist() == ["a", "a", "a", "a", "b", "b"]
        assert handle["normalization_mean"][:].tolist() == [0, 0, 0, 0, 15, 15]
        assert handle["normalization_std"][:].tolist() == [1, 1, 1, 1, 2, 2]
        assert handle["data"].attrs["units"] == "normalized"

    bad_recording = {"a": {"path": str(movie_dir), "frames": [0], "mean": 0.0, "std": 1.0}}
    json_path.write_text(json.dumps(bad_recording), encoding="utf-8")
    with pytest.raises(ValueError, match="within recording a"):
        MovieJSONDataset(json_path, dataset.window, ["custom.h5"])


def test_tiff_recipe_can_share_train_only_normalization(make_movie):
    movie = make_movie(frames=12, height=6, width=5).astype(np.float32)
    movie[6:] += 1000
    window = WindowSpec(pre_frame=1, post_frame=1)
    train = ArrayTemporalDataset(movie, window, end_frame=4, normalization_frames=slice(0, 6))
    val = ArrayTemporalDataset(movie, window, start_frame=7, **train.normalization_dict())
    assert train.local_mean == float(movie[:6].mean())
    assert train.normalization_dict() == val.normalization_dict()


def test_interrupted_inference_keeps_the_previous_output(tmp_path, make_movie):
    dataset = ArrayTemporalDataset(make_movie(frames=7, height=4, width=4), WindowSpec(1, 1))
    output = tmp_path / "published.h5"

    class FailAfterFirstBatch(torch.nn.Module):
        calls = 0

        def forward(self, inputs):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("interrupted")
            return inputs.mean(dim=1, keepdim=True)

    with h5py.File(output, "w") as handle:
        handle.attrs["previous_result"] = True
    with pytest.raises(RuntimeError, match="interrupted"):
        InferenceRunner(FailAfterFirstBatch(), dataset, output, batch_size=1).run()
    with h5py.File(output, "r") as handle:
        assert handle.attrs["previous_result"]
    assert list(tmp_path.iterdir()) == [output]
