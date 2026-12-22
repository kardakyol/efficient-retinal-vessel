import numpy as np
import pytest
import torch

from retinal_selflabel.core.datasets import RetinalVesselDataset, transform_images
from retinal_selflabel.core.loaders import DataLoader
from retinal_selflabel.core.models import create_loss, create_model
from retinal_selflabel.core.train import evaluate
from retinal_selflabel.core.utils import compute_dice

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return create_model("unet", "resnet34", None, 3, 1)


@pytest.fixture(scope="module")
def test_set(split):
    return RetinalVesselDataset(split[2], transform=transform_images("validation", 64), return_fov=True)


@pytest.mark.parametrize("training", [True, False])
def test_evaluation_does_not_change_the_model(model, test_set, training):
    model.train(training)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    evaluate(model, DataLoader(test_set, batch_size=4), create_loss(), CPU)
    assert model.training == training
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())


# in train mode batch norm would mix the images of a batch, so the score would depend on the batch size
def test_score_does_not_depend_on_the_batch_size(model, test_set):
    scores = [evaluate(model, DataLoader(test_set, batch_size=n), create_loss(), CPU)["dice"] for n in (1, 4, 6)]
    assert scores == pytest.approx([scores[0]] * 3, abs=1e-5)


# six images in batches of four and two: every image has to count once
def test_score_is_the_mean_over_images(model, test_set):
    model.eval()
    single = []
    with torch.no_grad():
        for image, target, fov in test_set:
            pred = (torch.sigmoid(model(image[None])) > 0.5).float()
            single.append(compute_dice(pred, target[None], fov=fov[None]))
    assert len(single) % 4
    result = evaluate(model, DataLoader(test_set, batch_size=4), create_loss(), CPU)
    assert result["dice"] == pytest.approx(np.mean(single), abs=1e-5)
