import json
import os
import sys

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")

from retinal_selflabel.core.datasets import RetinalVesselDataset, transform_images
from retinal_selflabel.core.models import create_loss, create_model
from retinal_selflabel.experiments import onnx_int8
from retinal_selflabel.experiments.onnx_int8 import OnnxModel, export, quantise

SIZE = 64


# a small network, trained for a few steps so that its output is more than noise
@pytest.fixture(scope="module")
def model(split):
    torch.manual_seed(0)
    data = RetinalVesselDataset(split[0][:8], transform=transform_images("validation", SIZE))
    images, targets = (torch.stack([data[i][k] for i in range(len(data))]) for k in (0, 1))
    net = create_model("unet", "resnet18", None, 3, 1).train()
    optimizer, loss = torch.optim.Adam(net.parameters(), lr=1e-3), create_loss("bce_dice")
    for _ in range(30):
        optimizer.zero_grad()
        loss(net(images), targets).backward()
        optimizer.step()
    return net.eval()


@pytest.fixture(scope="module")
def images(split):
    data = RetinalVesselDataset(split[2], transform=transform_images("validation", SIZE))
    return [data[i][0].numpy()[None] for i in range(len(data))]


@pytest.fixture(scope="module")
def fp32_path(model, tmp_path_factory):
    path = str(tmp_path_factory.mktemp("onnx") / "fp32.onnx")
    export(model, path, SIZE)
    return path


def logits(model, images):
    with torch.inference_mode():
        return np.concatenate([model(torch.from_numpy(x)).numpy() for x in images])


def test_onnx_gives_the_same_output_as_pytorch(model, images, fp32_path):
    assert np.abs(logits(OnnxModel(fp32_path), images) - logits(model, images)).max() < 1e-3


@pytest.mark.parametrize("method", ["MinMax", "Percentile"])
def test_int8_is_smaller_and_finds_the_same_pixels(images, fp32_path, method, tmp_path):
    path = str(tmp_path / "int8.onnx")
    quantise(fp32_path, path, images[:4], method)
    assert os.path.getsize(path) < 0.3 * os.path.getsize(fp32_path)
    assert os.listdir(tmp_path) == ["int8.onnx"]
    same = (logits(OnnxModel(path), images) > 0) == (logits(OnnxModel(fp32_path), images) > 0)
    assert same.mean() > 0.95


# Qualcomm's AI Hub refuses a file that lists its input or output a second time
def test_int8_lists_every_value_once(images, fp32_path, tmp_path):
    path = str(tmp_path / "int8.onnx")
    quantise(fp32_path, path, images[:4], "MinMax")
    graph = onnx.load(path).graph
    names = [x.name for x in graph.input] + [x.name for x in graph.output] + [x.name for x in graph.value_info]
    assert len(names) == len(set(names))


def test_script_keeps_the_better_int8_file(data_dir, split, model, tmp_path, monkeypatch):
    names = {part: [f"{s['dataset']}/{s['id']}" for s in rows] for part, rows in zip(("train", "val", "test"), split)}
    (tmp_path / "split.json").write_text(json.dumps(names))
    torch.save(model.state_dict(), tmp_path / "model.pt")
    monkeypatch.setattr(onnx_int8, "create_model", lambda *args: create_model("unet", "resnet18", None, 3, 1))
    monkeypatch.setattr(sys, "argv", ["onnx_int8", "--weights", str(tmp_path / "model.pt"), "--out_dir", str(tmp_path / "out"),
                                      "--data_dir", str(data_dir), "--split_file", str(tmp_path / "split.json"), "--img_size", str(SIZE)])
    onnx_int8.main()

    result = json.loads((tmp_path / "out/onnx_int8.json").read_text())
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["onnx_int8.json", "vessel_fp32.onnx", "vessel_int8.onnx"]
    assert result["test_dice"]["fp32"] == pytest.approx(result["test_dice"]["pytorch"], abs=1e-4)
    val = result["val_dice"]
    assert val[f"int8_{result['calibration_method']}"] == max(val["int8_MinMax"], val["int8_Percentile"])
