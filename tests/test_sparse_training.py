import albumentations as A
import cv2
import numpy as np
import pytest
import torch
from albumentations.pytorch import ToTensorV2

from retinal_selflabel.core.datasets import (
    MatchedPatchDataset, RetinalVesselDataset, SparseAnnotationSimulator, SparsePatchDataset,
    get_sparse_training_transforms,
)
from retinal_selflabel.core.full_image_sparse_dataset import (
    BoxOnlyDataset, FullImageSparseDataset, MaskedBCEDiceLoss, get_full_image_sparse_transforms,
)
from retinal_selflabel.core.loaders import DataLoader, seeded_loaders
from retinal_selflabel.core.models import create_loss
from retinal_selflabel.experiments.headline_fixed_split import box_placements, set_seed_strict


# crops and full images go through the same network, so they need the same channel order
def test_crops_and_full_images_share_the_channel_order(split):
    train = split[0]
    simulator = SparseAnnotationSimulator(train, patch_size=32, patches_per_image=1, seed=42)
    to_tensor = A.Compose([ToTensorV2()])
    crop, _ = SparsePatchDataset(train, simulator.patch_info, 32, transform=to_tensor)[0]
    full, _ = RetinalVesselDataset([train[simulator.patch_info[0]["sample_idx"]]], transform=to_tensor)[0]
    for image in (crop, full):
        red, green, blue = image.float().mean(dim=(1, 2))
        assert red > green > blue


@pytest.mark.parametrize("box", [16, 32])
def test_the_loss_mask_has_the_size_of_the_box(split, box):
    train = split[0]
    simulator = SparseAnnotationSimulator(train, patch_size=box, patches_per_image=1, seed=42)
    placements = box_placements(train, simulator)
    dataset = FullImageSparseDataset(train, placements, img_size=256,
                                     transform=get_full_image_sparse_transforms(256, train=False))
    for index, boxes in placements.items():
        height, width = cv2.imread(train[index]["mask_path"], cv2.IMREAD_GRAYSCALE).shape
        assert len(boxes) == 1 and boxes[0].size == box
        validity = dataset[index][2]
        assert float(validity.mean()) == pytest.approx(box * box / (height * width), rel=0.1)


# the crop at test scale is a piece of the resized image, with mirrored edges
@pytest.mark.parametrize("img_size, side", [(64, 32), (256, 64)])
def test_the_matched_crop_is_cut_from_the_resized_image(split, img_size, side):
    train = split[0]
    simulator = SparseAnnotationSimulator(train, patch_size=32, patches_per_image=1, seed=42)
    crops = MatchedPatchDataset(train, simulator.patch_info, 32, img_size, transform=A.Compose([ToTensorV2()]))
    whole = RetinalVesselDataset(train, transform=A.Compose([A.Resize(img_size, img_size), ToTensorV2()]))
    assert len(crops) == len(train)
    for index, patch in enumerate(crops.flat_patches):
        image, target = crops[index]
        full_image, full_target = whole[patch["sample_idx"]]
        assert image.shape[1:] == target.shape[1:] == (side, side)

        height, width = cv2.imread(train[patch["sample_idx"]]["mask_path"], cv2.IMREAD_GRAYSCALE).shape
        r0, r1, c0, c1 = crops.boxes[index]
        assert abs((r1 - r0) - 32 * img_size / height) <= 1 and abs((c1 - c0) - 32 * img_size / width) <= 1
        assert abs(r0 - patch["row"] * img_size / height) <= 0.5 and abs(c0 - patch["col"] * img_size / width) <= 0.5
        top, left = (side - (r1 - r0)) // 2, (side - (c1 - c0)) // 2
        inside = slice(top, top + r1 - r0), slice(left, left + c1 - c0)
        assert torch.equal(image[:, *inside], full_image[:, r0:r1, c0:c1])
        assert torch.equal(target[:, *inside], full_target.reshape(1, img_size, img_size)[:, r0:r1, c0:c1])


# the control without context must not see the pixels outside the box, the masked arm must
@pytest.mark.parametrize("dataset_class, sees_context", [(BoxOnlyDataset, False), (FullImageSparseDataset, True)])
def test_only_the_masked_arm_sees_pixels_outside_the_box(split, tmp_path, dataset_class, sees_context):
    sample = split[0][0]
    simulator = SparseAnnotationSimulator([sample], patch_size=32, patches_per_image=1, seed=42)
    placements = box_placements([sample], simulator)
    (box,) = placements[0]
    inside = slice(box.row, box.row + box.size), slice(box.col, box.col + box.size)
    image = cv2.imread(sample["image_path"])
    changed = 255 - image
    changed[inside] = image[inside]
    cv2.imwrite(str(tmp_path / "changed.png"), changed)

    pictures = []
    for path in (sample["image_path"], str(tmp_path / "changed.png")):
        dataset = dataset_class([{**sample, "image_path": path}], placements, img_size=image.shape[0],
                                transform=A.Compose([ToTensorV2()], additional_targets={"validity": "mask"}))
        pictures.append(dataset[0][0])
    assert torch.equal(*pictures) != sees_context
    rgb = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)
    assert torch.equal(pictures[0][:, *inside], rgb[:, *inside])


def test_masked_loss_ignores_pixels_outside_the_box():
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    target = (torch.rand(2, 1, 32, 32) > 0.8).float()
    validity = torch.zeros_like(target)
    validity[..., 8:16, 8:16] = 1
    loss = MaskedBCEDiceLoss()(logits, target, validity)
    loss.backward()
    assert torch.all(logits.grad[validity == 0] == 0)
    assert torch.any(logits.grad[validity == 1] != 0)
    changed = torch.where(validity == 1, target, 1 - target)
    assert MaskedBCEDiceLoss()(logits, changed, validity).item() == pytest.approx(loss.item())


def test_masked_loss_equals_the_plain_loss_when_everything_is_labelled():
    logits = torch.randn(2, 1, 32, 32)
    target = (torch.rand(2, 1, 32, 32) > 0.8).float()
    masked = MaskedBCEDiceLoss()(logits, target, torch.ones_like(target))
    assert masked.item() == pytest.approx(create_loss("bce_dice")(logits, target).item(), abs=1e-5)


def epochs(train, seed, n):
    set_seed_strict(seed)
    simulator = SparseAnnotationSimulator(train, patch_size=32, patches_per_image=1, seed=seed)
    crops = SparsePatchDataset(train, simulator.patch_info, 32, transform=get_sparse_training_transforms())
    with seeded_loaders(seed):
        loader = DataLoader(crops, batch_size=8, shuffle=True, num_workers=2)
        return [torch.cat([images for images, _ in loader]) for _ in range(n)]


def test_augmentation_changes_every_epoch_and_repeats_with_the_seed(split):
    crops = split[0]
    first, second = epochs(crops, 42, 3), epochs(crops, 42, 3)
    assert all(torch.equal(a, b) for a, b in zip(first, second))
    # compare as sets of crops, shuffling alone must not make the epochs look different
    keys = [{tuple(np.round(x.flatten()[:40].tolist(), 4)) for x in epoch} for epoch in first]
    assert keys[0] != keys[1] and keys[1] != keys[2]
