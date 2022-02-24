from __future__ import annotations

from typing import Any, Optional, Type, TypeVar, Union

import numpy as np
from gym.spaces.discrete import Discrete
from gym.spaces.space import Space
from gym.spaces.other.filter import Predicate
from gym.spaces.higher.space import HigherSpace


D_cov = TypeVar("D_cov", bound=Discrete, covariant=True)
MAX_SAMPLING_ATTEMPTS = 100


class Discretes(HigherSpace[D_cov]):
    def __init__(
        self,
        n: Optional[int | Predicate[int] | Space[int]] = None,
        seed: int = None,
        dtype: Type[D_cov] = None,
    ):
        super().__init__(seed=seed, dtype=None)
        self.n = n
        self.dtype = dtype or Discrete

    def sample(self) -> D_cov:
        # Sample the upper bound for the returned Discrete space.
        n: int
        if isinstance(self.n, int):
            n = self.n
        elif isinstance(self.n, Space):
            n = self.n.sample()
        elif callable(self.n):
            for attempt in range(MAX_SAMPLING_ATTEMPTS):
                n = self.np_random.randint(0, 10_000)
                if self.n(n):
                    break
            else:
                raise RuntimeError(
                    f"Unable to find an upper bound that would satisfy predicate {self.n}"
                )
        else:
            n = self.np_random.randint(0, 10_000)
        return self.dtype(n=n)

    def contains(self, x: Any) -> bool:
        if not isinstance(x, self.dtype):
            return False
        if callable(self.n):
            if not self.n(x.n):
                return False
        return True
