from __future__ import annotations

from abc import abstractmethod
from logging import getLogger as get_logger
from typing import (Any, TypeVar)
from gym.spaces.space import Space

logger = get_logger(__name__)

S_cov = TypeVar("S_cov", bound=Space, covariant=True)


class HigherSpace(Space[S_cov]):
    """ Base class for higher-order spaces (spaces of spaces / envs / etc). """
    @abstractmethod
    def contains(self, x: Any) -> bool:
        """Returns wether `x` is a Space that is described by this space."""

    @abstractmethod
    def sample(self) -> S_cov:
        """Samples a space from this space of spaces."""

    def __call__(self, s: Any) -> bool:
        return s in self
