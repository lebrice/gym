from typing import Any, Type, TypeVar, Union
from torch.utils.data import Dataset
from gym.spaces import Space
from gym.spaces.other.filter import ValueOrPredicateOrSpace

T_cov = TypeVar("T_cov", covariant=True)


class DatasetSpace(Space[Dataset[T_cov]]):
    def __init__(
        self,
        item: Space[T_cov],
        length: ValueOrPredicateOrSpace[int] = None,
        seed: int = None,
        dtype: Type[Dataset] = None,
    ):
        super().__init__(seed=seed)
        self.item = item
        self.length = length
        self.dtype = dtype

    def sample(self) -> Dataset:
        raise NotImplementedError()

    def contains(self, sample: Any) -> bool:
        if not isinstance(sample, Dataset):
            return False
        # TODO: What about datasets where the e.g. image shapes vary between items?
        first_item = sample[0]
        if not self.item(first_item):
            return False
        if self.length is not None:
            try:
                # Some datasets don't have a __len__
                l = len(sample)  # type: ignore
            except:
                # IF we have a length criteria, and the dataset doesn't have a length, return False.
                return False
            else:
                if isinstance(self.length, int):
                    return l == self.length
                # IF we have a length criteria, and the dataset's length doesn't match it, then No.
                if not self.length(l):
                    return False
        # If everything is met, then yay. the dataset is a part of this space.
        return True


from gym.spaces.tuple import Tuple as TupleSpace
from gym.spaces.box import Box
from gym.spaces.discrete import Discrete
from torchvision.datasets import MNIST, CIFAR10
from pathlib import Path
from ..other.image import PILImages, ImageSpace
from gym.spaces.other.transform import ToTorch
import numpy as np

d = MNIST(str(Path.home() / "data"), download=True)
MnistSpace = DatasetSpace(TupleSpace([PILImages(0, 255, (28, 28)), Discrete(10)]))
Cifar10Space = DatasetSpace(TupleSpace([PILImages(0, 255, (32, 32, 3)), Discrete(10)]))
d = CIFAR10(str(Path.home() / "data"), download=True)
x, y = d[0]

# IDEA: Create an overload for the to_tensor for these PIL image spaces, so that they give
assert False, DatasetSpace(TupleSpace([PILImages(0, 255, (28, 28)), Discrete(10)])).map(
    ToTorch()
)

