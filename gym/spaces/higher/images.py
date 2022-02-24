from typing import Any, Type, TypeVar, Union

from gym.spaces.box import Box
from .boxes import Boxes, Bound, Shape, DType
from gym.spaces.space import Space
from gym.spaces.other.image import ImageSpace
from gym.spaces.other.filter import Predicate
from gym.spaces.higher.discretes import Discretes, Discrete
from gym.spaces.other.filter import MatchesProperties, ValueOrPredicateOrSpace

Img = TypeVar("Img", bound=ImageSpace, covariant=True)
T = TypeVar("T")


class Images(Boxes[Img]):
    """ Space of image spaces. This can be used to describe the space of datasets for example."""

    def __init__(
        self,
        low: ValueOrPredicateOrSpace[Bound] = None,
        high: ValueOrPredicateOrSpace[Bound] = None,
        shape: ValueOrPredicateOrSpace[Shape] = None,
        height: ValueOrPredicateOrSpace[int] = None,
        width: ValueOrPredicateOrSpace[int] = None,
        channels: ValueOrPredicateOrSpace[int] = None,
        channels_first: ValueOrPredicateOrSpace[bool] = None,
        dtype: ValueOrPredicateOrSpace[Type] = None,
        space_dtype: Type[Img] = ImageSpace,  # type: ignore
    ) -> None:
        super().__init__(
            low=low, high=high, shape=shape, dtype=dtype, space_dtype=space_dtype
        )
        self.height = height
        self.width = width
        self.channels = channels
        self.channels_first = channels_first
        self.match = MatchesProperties(
            low=self.low,
            high=self.high,
            shape=self.shape,
            height=self.height,
            width=self.width,
            channels=self.channels,
            channels_first=self.channels_first,
            dtype=self.dtype,
        )

    def contains(self, x: Any) -> bool:
        return super().contains(x) and self.match(x)

    def sample(self) -> Img:
        max_attempts = 10
        for attempt in range(max_attempts):
            image_space = super().sample()
            print(f"Attempt #{attempt}: {image_space}")
            if image_space in self:
                return image_space
        raise RuntimeError(
            f"Unable to sample compliant image space in {max_attempts} attempts!"
        )

