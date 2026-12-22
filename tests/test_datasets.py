import json
import random
from pathlib import Path

import pytest

from retinal_selflabel.core.datasets import dataset_splitting, feature_discovery, load_split


def names(samples):
    return [f"{s['dataset']}/{s['id']}" for s in samples]


def test_every_image_is_paired(samples):
    assert len(samples) == 30
    assert all(s["fov_path"] for s in samples if s["dataset"] != "CHASE")
    assert not any(s["fov_path"] for s in samples if s["dataset"] == "CHASE")


# the order in which a folder is listed differs between machines, the split must not
def test_split_does_not_depend_on_listing_order(data_dir, monkeypatch):
    expected = [names(part) for part in dataset_splitting(feature_discovery(data_dir))]
    listing = list(data_dir.rglob("*"))
    random.Random(1).shuffle(listing)
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: iter(listing))
    assert [names(part) for part in dataset_splitting(feature_discovery(data_dir))] == expected


def test_split_parts_do_not_overlap(samples, split):
    train, val, test = (set(names(part)) for part in split)
    assert not (train & val or train & test or val & test)
    assert train | val | test == set(names(samples))


def test_load_split_follows_the_file(samples, tmp_path):
    wanted = {"train": names(samples)[5:9], "val": names(samples)[:2], "test": names(samples)[20:23]}
    path = tmp_path / "split.json"
    path.write_text(json.dumps(wanted))
    assert dict(zip(wanted, map(names, load_split(samples[::-1], path)))) == wanted
    path.write_text(json.dumps({**wanted, "test": ["HRF/not_there"]}))
    with pytest.raises(FileNotFoundError):
        load_split(samples, path)


def test_committed_split():
    parts = json.loads((Path(__file__).parents[1] / "splits/split42.json").read_text())
    assert [len(parts[k]) for k in ("train", "val", "test")] == [63, 12, 18]
    assert len(set(sum(parts.values(), []))) == 93
