from abc import ABC, abstractmethod
from typing import Any, Optional, Sequence, TypeVar, Union

import numpy as np

from gym.spaces.space import Space

A = TypeVar("A")
B = TypeVar("B")


class UnionSpace(Space[Union[A, B]]):
    """ Union of different spaces.
    
    When sampling, chooses a space from `spaces` according to the `probabilities` argument if
    passed, otherwise samples from one of the spaces, uniformly.
    """

    def __init__(
        self,
        *spaces: Union[Space[A], Space[B]],
        probabilities: Sequence[float] = None,
        seed: Optional[int] = None,
        sample_from_index: int = None,
    ):
        super().__init__(seed=seed)
        self.spaces = spaces
        self.n = len(self.spaces)
        if sample_from_index is not None:
            if probabilities is not None:
                raise RuntimeError(
                    f"Can only use one of `sample_from_index` and `probabilities."
                )
            probabilities = [
                1.0 if i == sample_from_index else 0.0 for i in range(self.n)
            ]
        self.probabilities = list(probabilities or np.ones(self.n) / self.n)

    def sample(self) -> Union[A, B]:
        selected_space_index = self.np_random.choice(self.n, p=self.probabilities)
        return self.spaces[selected_space_index].sample()

    def contains(self, x: Any) -> bool:
        return any(x in space for space in self.spaces)


T_cov = TypeVar("T_cov", covariant=True)
from .nonespace import NoneSpace


class OptionalSpace(UnionSpace[T_cov, None]):
    def __init__(
        self,
        space: Space[T_cov],
        probabilities: Sequence[float] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(space, NoneSpace(), probabilities=probabilities, seed=seed)


class IntersectionSpace(Space[T_cov], ABC):
    def __init__(
        self, *spaces: Union[Space[T_cov], Space[T_cov]], seed: Optional[int] = None
    ):
        super().__init__(seed=seed)
        self.spaces = spaces
        self.n = len(self.spaces)

    @abstractmethod
    def sample(self) -> T_cov:
        raise NotImplementedError(
            f"Need to implement this method to sample an intersection of the spaces {self.spaces}"
        )

    def contains(self, x: Any) -> bool:
        return all(x in space for space in self.spaces)
