from typing import Any, Type, TypeVar, Union
from torch.utils.data import Dataset
from gym.spaces import Space
from gym.spaces.other.filter import ValueOrPredicateOrSpace

T_cov = TypeVar("T_cov", covariant=True)

# TODO: Clarify, is item arg here not supposed to be a space of spaces?
class Datasets(Space[Dataset[T_cov]]):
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
            assert False, (first_item[0].dtype, self.item[0].dtype)
            return False
        if self.length is not None:
            try:
                # Some datasets don't have a __len__
                l = len(sample)  # type: ignore
            except:
                # IF we have a length criteria, and the dataset doesn't have a length, return False.
                return False
            else:
                # IF we have a length criteria, and the dataset's length doesn't match it, then No.
                if not self.length(l):
                    return False
        # If everything is met, then yay. the dataset is a part of this space.
        return True
