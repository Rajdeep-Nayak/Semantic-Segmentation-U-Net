from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from carla_seg.data import find_pairs, recording_id, split_by_group


def _fake_dataset(root: Path, folders=("dataA", "dataB", "dataC", "dataD", "dataE"), frames=6):
    for f in folders:
        for sub in ("CameraRGB", "CameraSeg"):
            (root / f / f / sub).mkdir(parents=True)
        for rec in ("F1", "F2"):
            for i in range(frames):
                name = f"{rec}-{i}.png"
                Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(root / f / f / "CameraRGB" / name)
                Image.fromarray(np.full((8, 8, 3), 7, np.uint8)).save(root / f / f / "CameraSeg" / name)


def test_recording_id():
    assert recording_id("F6-50.png") == "F6"
    assert recording_id("02_00_000.png") == "02_00"


def test_no_folder_is_split_across_sets(tmp_path):
    _fake_dataset(tmp_path)
    pairs = find_pairs(tmp_path)
    assert len(pairs) == 5 * 2 * 6
    train, val, test = split_by_group(pairs, by="folder")
    folders = [{p.group.split("/")[0] for p in part} for part in (train, val, test)]
    assert not (folders[0] & folders[1] or folders[0] & folders[2] or folders[1] & folders[2])
    assert len(train) + len(val) + len(test) == len(pairs)


def test_single_folder_falls_back_to_recordings(tmp_path):
    _fake_dataset(tmp_path, folders=("dataA",), frames=4)
    pairs = [p for p in find_pairs(tmp_path)]
    with pytest.raises(ValueError):  # only 2 recordings: can't make 3 leak-free sets
        split_by_group(pairs)
