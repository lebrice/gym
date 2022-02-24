from torchvision.datasets import FakeData

from gym.spaces.discrete import Discrete
from .datasets import Datasets
from gym.spaces.other.union import UnionSpace
from gym.spaces.other.image import ImageSpace, PILImages
from gym.spaces.tuple import Tuple
import numpy as np


def test_datasets():
    dataset_space = Datasets(
        # item=Tuple([ImageSpace(low=0, high=256, shape=(3, 32, 32)), Discrete(10),]),
        item=Tuple(
            [
                UnionSpace(
                    PILImages(low=0, high=256, shape=(32, 32, 3)),
                    ImageSpace(low=0.0, high=1.0, shape=(3, 32, 32)),
                    sample_from_index=1,
                ),
                Discrete(10),
            ]
        ),
        length=lambda l: l < 10_000,
    )
    from torchvision.transforms import ToTensor

    dataset = FakeData(
        size=1000, image_size=(3, 32, 32), num_classes=10, transform=ToTensor()
    )
    assert dataset in dataset_space

    # NOTE: Interestingly, this doesn't work:
    # dataset = FakeData(
    #     size=1000, image_size=(32, 32, 3), num_classes=10, transform=None
    # )
    # assert dataset in dataset_space

    # But this does:
    dataset = FakeData(
        size=1000, image_size=(3, 32, 32), num_classes=10, transform=None
    )
    assert dataset in dataset_space

    dataset = FakeData(
        size=100_000, image_size=(3, 32, 32), num_classes=10, transform=ToTensor()
    )
    assert dataset not in dataset_space

