# data loaders with reproducible shuffling and augmentation

import random
from contextlib import contextmanager

import numpy as np
import torch
import torch.utils.data as tud

_shuffle_generator = None


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    # albumentations 2 keeps its own generator. Workers are forked again every epoch, so
    # without this line each epoch replays the same augmentations
    transform = getattr(tud.get_worker_info().dataset, "transform", None)
    if hasattr(transform, "set_random_seed"):
        transform.set_random_seed(worker_seed)


class DataLoader(tud.DataLoader):
    def __init__(self, *args, **kwargs):
        if kwargs.get("num_workers", 0):
            kwargs.setdefault("worker_init_fn", seed_worker)
        if kwargs.get("shuffle", False) and _shuffle_generator is not None:
            kwargs.setdefault("generator", _shuffle_generator)
        super().__init__(*args, **kwargs)


# inside this block every shuffled loader draws from one generator seeded with `seed`
@contextmanager
def seeded_loaders(seed):
    global _shuffle_generator
    previous = _shuffle_generator
    _shuffle_generator = torch.Generator()
    _shuffle_generator.manual_seed(seed)
    try:
        yield
    finally:
        _shuffle_generator = previous
