import pytest
import torch

from retinal_selflabel.core.utils import compute_all_metrics, compute_dice, compute_specificity

TARGET = torch.tensor([[[[1., 1., 0., 0.],
                         [0., 0., 0., 0.]]]])
PRED = torch.tensor([[[[1., 0., 1., 0.],
                       [0., 0., 0., 0.]]]])


def test_dice_by_hand():
    # one hit, one miss, one false alarm: 2 * 1 / (2 + 2)
    assert compute_dice(PRED, TARGET) == pytest.approx(0.5)
    assert compute_dice(TARGET, TARGET) == pytest.approx(1.0)


def test_pixels_outside_the_field_of_view_do_not_count():
    fov = torch.ones_like(TARGET)
    fov[..., 0, 2] = 0  # hides the false alarm
    assert compute_dice(PRED, TARGET, fov=fov) == pytest.approx(2 / 3)
    # a black border is a free true negative unless it is left out
    fov = torch.ones_like(TARGET)
    fov[..., 1, :] = 0
    assert compute_specificity(PRED, TARGET) == pytest.approx(5 / 6)
    assert compute_specificity(PRED, TARGET, fov=fov) == pytest.approx(1 / 2)


def test_all_metrics_threshold_the_probabilities():
    result = compute_all_metrics(PRED * 0.8 + 0.1, TARGET)
    assert result["dice"] == pytest.approx(0.5)
    assert result["sensitivity"] == pytest.approx(0.5)
    assert result["iou"] == pytest.approx(1 / 3)
