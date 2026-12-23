from argparse import Namespace

import pytest

from retinal_selflabel.core import models, train
from retinal_selflabel.experiments import headline_fixed_split as headline


# every arm, end to end, on tiny images. Checks the wiring, not the scores
def test_all_arms_run(data_dir, tmp_path, monkeypatch):
    def small_model(architecture="unet", encoder="resnet34", encoder_weights="imagenet", in_channels=3, classes=1):
        return models.create_model(architecture, "resnet18", None, in_channels, classes)

    def short_args(*args):
        settings = make_args(*args)
        settings.epochs_baseline = settings.epochs_sparse = 2
        settings.finetune_epochs, settings.max_iterations = 1, 2
        return settings

    make_args = headline.make_args
    monkeypatch.setattr(headline, "make_args", short_args)
    monkeypatch.setattr(headline, "create_model", small_model)
    monkeypatch.setattr(train, "create_model", small_model)

    args = Namespace(data_dir=str(data_dir), out_dir=str(tmp_path), patch_size=32, img_size=64, tag=None, force=False,
                     deterministic=False, no_cuda=True, split_file=None, split_seed=42, save_models=True)
    result = headline.run_one(42, list(headline.ARM_KEY), args)

    assert (tmp_path / "nondet_split42_seed42_r0.json").exists()
    assert {p.name for p in (tmp_path / "models").iterdir()} == {
        f"nondet_split42_seed42_r0_{arm}.pt" for arm in headline.ARM_KEY}
    for arm in headline.ARM_KEY.values():
        assert 0 <= result[arm]["dice"] <= 1
        assert set(result[f"{arm}_per_dataset"]) == {"DRIVE", "CHASE", "HRF"}
    images = result["n_train"] + result["n_val"] + result["n_test"]
    assert images == 30
    assert result["annotation_coverage"] == pytest.approx(32 * 32 / ((160 * 240 + 146 * 141 + 150 * 156) / 3), rel=0.05)
