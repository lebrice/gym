from __future__ import annotations
from abc import abstractmethod
from typing import Callable, Generic, TypeVar, Optional, Sequence, Type
from gym.spaces.space import Space
from typing import List
from .filter import Predicate
from gym.spaces.space import SpaceWrapper

T = TypeVar("T")
V = TypeVar("V")
T_cov = TypeVar("T_cov", covariant=True)
T_cot = TypeVar("T_cot", contravariant=True)
V_cov = TypeVar("V_cov", covariant=True)

from typing import Protocol, runtime_checkable


import operator
import functools
from dataclasses import dataclass
from typing import Any


# TODO: Make the default of to_tensor.__call__ for a space input just return space.map(self), and
# then have the to_tensor register a handler for PIL images.


class Transform(Protocol[T_cot, V_cov]):
    def __call__(self, x: T_cot) -> V_cov:
        ...


@runtime_checkable
class InvertibleTransform(Transform[T, V], Protocol):
    @abstractmethod
    def __call__(self, v: T) -> V:
        ...

    @abstractmethod
    def __invert__(self) -> "InvertibleTransform[V, T]":
        ...


class Compose(List[Transform], Transform[T_cot, V_cov]):
    def __call__(self, input):
        out = input
        for transform in self:
            out = transform(out)
        return out


# @dataclass(frozen=True)
# class Transform(Generic[T_cot, V_cov]):
#     f: Callable[[T_cot], V_cov]

#     def __call__(self, x: T_cot) -> V_cov:
#         return self.f(x)

# @dataclass(frozen=True)
# class InvertibleTransform(Transform[T, V]):
#     f: Callable[[T], V]
#     f_inv: Callable[[V], T]

#     def __invert__(self) -> Transform[V, T]:
#         return InvertibleTransform(f=self.f_inv, f_inv=self.f)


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
            predicate(x) for predicate in self.predicates
        )

    def sample(self, max_attempts=0) -> T_cov:
        sample = self.space.sample()
        attempts = 0

        while not all(pred(sample) for pred in self.predicates):
            sample = self.space.sample()
            attempts += 1
            if max_attempts and attempts == max_attempts:
                raise RuntimeError(
                    f"Unable to find a valid sample in fewer than {max_attempts} attempts."
                )
        return sample

    def where(self, *predicates: Predicate[T_cov]) -> FilteredSpace[T_cov]:
        cls = type(self)
        return cls(self.space, predicates=self.predicates + list(predicates))

    def __repr__(self):
        return repr(self.space) + ".where(" + repr(self.predicates) + ")"


class TransformedSpace(SpaceWrapper[T_cov]):
    def __init__(
        self,
        space: Space[V_cov],
        transform: Callable[[V_cov], T_cov],
        inverse_transform: Optional[Callable[[T_cov], V_cov]] = None,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[Type | str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(space, shape=shape, dtype=dtype, seed=seed)
        self.transform = transform
        self.inverse_transform = inverse_transform
        if self.inverse_transform is None and isinstance(
            self.transform, InvertibleTransform
        ):
            self.inverse_transform = self.transform.__invert__()

    def sample(self) -> T_cov:
        sample = self.space.sample()
        transformed_sample = self.transform(sample)
        return transformed_sample

    def contains(self, x) -> bool:
        if self.inverse_transform is None:
            raise NotImplementedError(
                f"Can't use `contains` since an inverse transform wasn't passed and the transform "
                f"{self.transform} wasn't marked as invertible."
            )
        try:
            x_original = self.inverse_transform(x)
        except Exception as exc:
            print(exc)
            return False
        else:
            return super().contains(x_original)

    def __str__(self):
        return f"{type(self).__name__}({self.space}, transform={self.transform})>"


@dataclass(frozen=True)
class Multiply(InvertibleTransform):
    v: Any

    def __call__(self, x):
        return x * self.v

    def __invert__(self) -> Divide:
        return Divide(self.v)

    def __matmul__(self, other: Transform):
        if not callable(other):
            raise NotImplementedError(self, other)
        if isinstance(other, Compose):
            return Compose([self, *other])
        return Compose([self, other])


@dataclass(frozen=True)
class Divide(InvertibleTransform):
    v: Any

    def __call__(self, x):
        return x / self.v

    def __invert__(self) -> Multiply:
        return Multiply(self.v)


@dataclass(frozen=True)
class Add(InvertibleTransform):
    v: Any

    def __call__(self, x):
        return x + self.v

    def __invert__(self) -> Subtract:
        return Subtract(self.v)


@dataclass(frozen=True)
class Subtract(InvertibleTransform):
    v: Any

    def __call__(self, x):
        return x - self.v

    def __invert__(self) -> Add:
        return Add(self.v)


import torch
import numpy as np


@functools.singledispatch
def numpy_to_torch(v: np.ndarray, **kwargs) -> torch.Tensor:
    return torch.as_tensor(v, **kwargs)


@functools.singledispatch
def torch_to_numpy(v: torch.Tensor) -> np.ndarray:
    return v.detach().cpu().numpy()


@dataclass(frozen=True)
class ToTorch(InvertibleTransform[np.ndarray, torch.Tensor]):
    device: Optional[torch.device] = None
    dtype: Optional[torch.dtype] = None

    def __call__(self, v: np.ndarray) -> torch.Tensor:
        return numpy_to_torch(v, device=self.device, dtype=self.dtype)

    def __invert__(self) -> Transform[torch.Tensor, np.ndarray]:
        return functools.partial(torch_to_numpy)

