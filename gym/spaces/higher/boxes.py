import inspect
import typing
from typing import Any, Optional, Sequence, Tuple, Type, TypeVar, Union

import numpy as np

from gym.spaces.box import Box
from gym.spaces.space import Space
from gym.spaces.other.filter import Predicate, ValueOrPredicateOrSpace
from gym.spaces.higher.space import HigherSpace

Shape = Tuple[int, ...]
DType = Union[np.dtype, Type]
Bound = Union[float, np.ndarray]
B = TypeVar("B", bound=Box, covariant=True)


class Boxes(HigherSpace[B]):
    """Space of Box spaces."""

    def __init__(
        self,
        low: ValueOrPredicateOrSpace[Bound] = None,
        high: ValueOrPredicateOrSpace[Bound] = None,
        shape: ValueOrPredicateOrSpace[Shape] = None,
        dtype: ValueOrPredicateOrSpace[DType] = None,
        space_dtype: Type[B] = Box,  # type: ignore
    ) -> None:
        super().__init__(shape=None, dtype=None)
        self.box_shape: Optional[Union[Shape, Predicate[Shape]]] = shape  # type: ignore
        self.box_dtype = dtype
        self.low = low
        self.high = high
        self.space_dtype: Type[B] = space_dtype

    @property
    def shape(self) -> Optional[ValueOrPredicateOrSpace[Shape]]:  # type: ignore
        return self.box_shape

    @property
    def dtype(self) -> Optional[ValueOrPredicateOrSpace[DType]]:  # type: ignore
        return self.box_dtype

    @dtype.setter
    def dtype(self, v: Optional[ValueOrPredicateOrSpace[DType]]) -> None:
        self.box_dtype = v

    def __repr__(self) -> str:
        return f"{type(self).__name__}(low={self.low}, high={self.high}, shape={self.box_shape}, dtype={self.box_dtype})"

    def sample(self) -> B:
        """Sample a box space from this distribution."""
        if isinstance(self.low, Space) and isinstance(self.high, Space):
            lower_bound = self.low.sample()
            assert isinstance(self.high, Box)
            interval_space = Box(low=lower_bound, high=self.high.high)
            upper_bound = interval_space.sample()
            # TODO: Make sure that low/high fit the dtype, if specified.
            return self.space_dtype(low=lower_bound, high=upper_bound)
        raise NotImplementedError()

    def contains(self, x: Any) -> bool:
        if not isinstance(x, self.space_dtype):
            return False
        return all(
            [self._matches_dtype(x), self._matches_shape(x), self._matches_bounds(x),]
        )

    def _matches_dtype(self, space: Box) -> bool:
        if self.dtype is None:
            return True
        if inspect.isclass(self.dtype):
            dtype: Type = space.dtype
            if not issubclass(dtype, self.dtype):
                return False
        if callable(self.dtype):
            dtype_pred: Predicate[DType] = self.dtype
            return dtype_pred(space.dtype)
        # Check the compatibility of np/torch dtypes, e.g. float32 <= float64
        return np.can_cast(space.dtype, self.dtype)

    def _matches_shape(self, space: Box) -> bool:
        if self.shape is None:
            return True

        if isinstance(self.shape, tuple):
            # Check if the shapes can be broadcasted / match somehow?
            try:
                np.broadcast_to(space.low, self.shape)
            except ValueError:
                return False
            else:
                return True
        # NOTE: Should we call the predicate if the space doesn't have a shape?
        if callable(self.shape) and space.shape is not None:
            shape: Predicate[Shape] = self.shape  # linting bug.
            if not shape(space.shape):
                return False
        return True

    def _matches_bounds(self, space: Box) -> bool:
        if not self._matches_shape(space):
            return False
        if self.low is None and self.high is None:
            return True
        # The lower bound of the space must be higher than our lower bound:
        o_low: np.ndarray = space.low
        if callable(self.low):
            if not self.low(o_low):
                return False
        elif self.low is not None:
            s_low = typing.cast(Union[float, np.ndarray], self.low)
            if not np.greater_equal(s_low, o_low).all():
                return False
        # The upper bound of the space must be lower than our upper bound:
        o_high: np.ndarray = space.high
        if callable(self.high):
            if not self.high(o_high):
                return False
        elif self.high is not None:
            s_high = typing.cast(Union[float, np.ndarray], self.high)
            if not np.less_equal(s_high, o_high).all():
                return False
        return True
