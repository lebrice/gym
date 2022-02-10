from __future__ import annotations
from abc import ABC, abstractmethod
import functools
from typing import Callable, Generic, Reversible, TypeVar, Optional, Sequence, Type
from gym.spaces.space import Space

T_cov = TypeVar("T_cov", covariant=True)


class SpaceWrapper(Space[T_cov]):
    """Base class for wrapper around spaces."""

    def __init__(
        self,
        space: Space,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[Type | str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(
            shape=shape if shape is not None else space.shape,
            dtype=dtype or space.dtype,
            seed=seed,
        )
        self.space = space

    def __getattr__(self, attr: str):
        if attr.startswith("_"):
            raise AttributeError(f"Attempted to get missing private attribute '{attr}'")
        return getattr(self.space, attr)

    def seed(self, seed: Optional[int] = None):
        """Seed the rng of the wrapped space."""
        return self.space.seed(seed)

    def sample(self) -> T_cov:
        """Take a sample from the wrapped space."""
        return self.space.sample()

    def contains(self, x) -> bool:
        """Checks if the wrapped space contains this sample."""
        return self.space.contains(x)

    def __str__(self):
        return f"<{type(self).__name__}{self.space}>"

    def __repr__(self) -> str:
        return str(self)

    def to_jsonable(self, sample_n):
        """Convert a batch of samples from this space to a JSONable data type."""
        return self.space.to_jsonable(sample_n)

    def from_jsonable(self, sample_n):
        """Convert a JSONable data type to a batch of samples from this space."""
        return self.space.from_jsonable(sample_n)

import operator

operator.mul
V_cov = TypeVar("V_cov", covariant=True)


T_cov = TypeVar("T_cov", covariant=True)
from .wrappers import SpaceWrapper
from typing import List
from .predicates import Predicate


class FilteredSpace(SpaceWrapper[T_cov]):
    """Adds assumptions (predicates) to a space, limiting the samples that are considered valid.

    ```python
    space: Space[Discrete] = Discretes().where(lambda n: n % 2 == 0)

    assert Discrete(2) in space
    assert Discrete(3) not in space
    ```
    """

    def __init__(self, space: Space[T_cov], predicates: List[Predicate[T_cov]]):
        super().__init__(space=space)
        self.space = space
        self.predicates = predicates

    def contains(self, x) -> bool:
        """Checks if the wrapped space contains this sample and if it fits all assumptions."""
        return self.space.contains(x) and all(
            assumption(x) for assumption in self.predicates
        )

    def where(self, *assumptions: Predicate[T_cov]) -> FilteredSpace[T_cov]:
        cls = type(self)
        return cls(self.space, assumptions=self.predicates + list(assumptions))

    def __repr__(self):
        return repr(self.space) + ".where(" + repr(self.predicates) + ")"


class TransformedSpace(SpaceWrapper[T_cov]):
    def __init__(
        self,
        space: Space[V_cov],
        transform: Callable[[V_cov], T_cov],
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[Type | str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(space, shape=shape, dtype=dtype, seed=seed)
        self.transform = transform

    def sample(self) -> T_cov:
        sample = self.space.sample()
        transformed_sample = self.transform(sample)
        return transformed_sample

    def contains(self, x) -> bool:
        if not isinstance(self.transform, ReversibleTransform):
            raise NotImplementedError(
                f"Can't use `contains` since transform `{self.transform}` isn't a "
                f"ReversibleTransform."
            )
        return super().contains(x)


T = TypeVar("T")
R = TypeVar("R")
from typing import Protocol, runtime_checkable

@runtime_checkable
class ReversibleTransform(Protocol[T, R]):
    @abstractmethod
    def __call__(self, v: T) -> R:
        ...
    @abstractmethod
    def __invert__(self) -> "ReversibleTransform[R, T]":
        ...

import operator
import functools
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Multiply(ReversibleTransform):
    v: Any
    
    def __call__(self, x):
        return x * self.v

    def __invert__(self) -> Divide:
        return Divide(self.v)


@dataclass(frozen=True)
class Divide(ReversibleTransform):
    v: Any
    
    def __call__(self, x):
        return x / self.v

    def __invert__(self) -> Multiply:
        return Multiply(self.v)


@dataclass(frozen=True)
class Add(ReversibleTransform):
    v: Any
    
    def __call__(self, x):
        return x + self.v

    def __invert__(self) -> Subtract:
        return Subtract(self.v)


@dataclass(frozen=True)
class Subtract(ReversibleTransform):
    v: Any
    
    def __call__(self, x):
        return x - self.v

    def __invert__(self) -> Add:
        return Add(self.v)
