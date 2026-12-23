import json
import sys

import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnxscript")
if sys.platform != "linux":
    pytest.skip("the timing script pins a process to one core, which only works on Linux", allow_module_level=True)

from retinal_selflabel.core.models import create_model
from retinal_selflabel.experiments import onnx_timing
from retinal_selflabel.experiments.onnx_int8 import export

SIZE = 64


# the same untrained network as a PyTorch file and as an ONNX file
def test_both_files_are_timed_on_one_core_and_score_the_same(data_dir, split, tmp_path, monkeypatch):
    model = create_model("unet", "resnet34", None, 3, 1)
    torch.save(model.state_dict(), tmp_path / "model.pt")
    export(model, str(tmp_path / "model.onnx"), SIZE)
    names = [f"{sample['dataset']}/{sample['id']}" for sample in split[2]]
    (tmp_path / "split.json").write_text(json.dumps({"test": names}))

    monkeypatch.setattr(sys, "argv", ["onnx_timing",
                                      "--models", str(tmp_path / "model.pt"), str(tmp_path / "model.onnx"),
                                      "--photo", str(data_dir / "HRF/images/01_h.png"),
                                      "--out_dir", str(tmp_path / "out"),
                                      "--data_dir", str(data_dir), "--split_file", str(tmp_path / "split.json"),
                                      "--rounds", "2", "--runs", "3", "--img_size", str(SIZE)])
    onnx_timing.main()

    models = json.loads((tmp_path / "out/onnx_timing.json").read_text())["models"]
    assert list(models) == ["model.pt", "model.onnx"]
    for result in models.values():
        assert result["cores"] == 1
        assert 0 < result["fastest_ms"] <= result["median_ms"] <= result["p95_ms"]
        # the weights alone take this much
        assert result["peak_memory_mb"] > result["file_mb"]
    assert models["model.onnx"]["test_dice"] == pytest.approx(models["model.pt"]["test_dice"], abs=1e-4)
