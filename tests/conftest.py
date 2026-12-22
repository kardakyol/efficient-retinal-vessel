import cv2
import numpy as np
import pytest

from retinal_selflabel.core.datasets import dataset_splitting, feature_discovery


def _picture(rng, height, width):
    mask = np.zeros((height, width), np.uint8)
    for _ in range(6):
        points = rng.integers(0, [width, height], (4, 2)).astype(np.int32)
        cv2.polylines(mask, [points], False, 255, max(2, width // 60))
    image = np.zeros((height, width, 3), np.uint8)
    image[...] = (40, 90, 170)  # BGR, reddish like a fundus photo
    image[mask > 0] = (20, 40, 110)
    image = np.clip(image + rng.normal(0, 12, image.shape), 0, 255).astype(np.uint8)
    fov = np.zeros((height, width), np.uint8)
    cv2.circle(fov, (width // 2, height // 2), int(min(height, width) * 0.48), 255, -1)
    return image, mask, fov


def _write(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), array)


# ten small images per corpus, in the folder layout of the Kaggle download
@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    rng = np.random.default_rng(0)
    for i in range(1, 11):
        image, mask, fov = _picture(rng, 160, 240)
        _write(root / f"HRF/images/{i:02d}_h.png", image)
        _write(root / f"HRF/manual1/{i:02d}_h.png", mask)
        _write(root / f"HRF/mask/{i:02d}_h_mask.png", fov)
        image, mask, fov = _picture(rng, 146, 141)
        _write(root / f"DRIVE/training/images/{i + 20}_training.png", image)
        _write(root / f"DRIVE/training/1st_manual/{i + 20}_manual1.png", mask)
        _write(root / f"DRIVE/training/mask/{i + 20}_training_mask.png", fov)
        image, mask, _ = _picture(rng, 150, 156)
        _write(root / f"CHASE/images/Image_{i:02d}L.png", image)
        _write(root / f"CHASE/masks/Image_{i:02d}L_1stHO.png", mask)
    return root


@pytest.fixture(scope="session")
def samples(data_dir):
    return feature_discovery(data_dir)


@pytest.fixture(scope="session")
def split(samples):
    return dataset_splitting(samples, val_frac=0.15, test_frac=0.2, seed=42)
