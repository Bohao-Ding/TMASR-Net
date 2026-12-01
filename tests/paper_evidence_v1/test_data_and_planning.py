from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import tifffile

from deepinterpolation_improve.experiments.paper_evidence_v1.data import (
    NeurofinderCentreFrameDataset,
    Normalisation,
    build_recording_datasets,
    find_frames,
)
from deepinterpolation_improve.experiments.paper_evidence_v1.study import expand_tasks


def test_quick_screen_is_eight_single_seed_tasks_with_locked_splits() -> None:
    root = Path(__file__).resolve().parents[2]
    tasks = expand_tasks(
        root / "configs" / "exploratory" / "quick_screen.json",
        validate_paths=False,
    )
    assert len(tasks) == 8
    assert {task.seed for task in tasks} == {0}
    assert {task.recording for task in tasks} == {"01.00"}
    assert {task.window for task in tasks} == {"w2"}
    assert {task.input_channels for task in tasks} == {4}


def test_dataset_uses_neighbours_but_not_centre_frame() -> None:
    with TemporaryDirectory(prefix="dip_structural_test_") as temporary:
        root = Path(temporary)
        images = root / "images"
        images.mkdir()
        for index in range(12):
            tifffile.imwrite(images / f"image{index:05d}.tiff", np.full((8, 8), index, dtype=np.float32))
        split = {
            "input_offsets": [-2, -1, 1, 2],
            "purged_splits": {"train": [2, 4], "val": [5, 7], "test": [8, 9]},
        }
        split_path = root / "split.json"
        split_path.write_text(json.dumps(split), encoding="utf-8")
        dataset = NeurofinderCentreFrameDataset(root, split_path, "train", Normalisation(0.0, 1.0, 12))
        sample = dataset[0]
        assert sample["frame_index"] == 2
        assert sample["target"].unique().item() == 2.0
        assert sample["input"][:, 0, 0].tolist() == [0.0, 1.0, 3.0, 4.0]
        assert len(find_frames(root)) == 12


def test_declared_split_checks_neighbours_and_normalizes_on_training_prefix(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    for i in range(15):
        tifffile.imwrite(images / f"frame{i:02}.tiff", np.full((4, 4), i, dtype=np.float32))
    split = {
        "input_offsets": [-1, 1],
        "raw_splits": {"train": [3, 6], "val": [7, 10], "test": [11, 14]},
        "purged_splits": {"train": [4, 5], "val": [8, 9], "test": [12, 13]},
        "total_frames": 15,
    }
    path = tmp_path / "split.json"
    path.write_text(json.dumps(split), encoding="utf-8")
    datasets, stats = build_recording_datasets(tmp_path, path)
    assert stats.mean == 4.5
    assert stats.source_frame_count == 4
    assert datasets["val"][0]["frame_index"] == 8
    split["purged_splits"]["val"][0] = 7
    path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="val centres or neighbours"):
        build_recording_datasets(tmp_path, path)
