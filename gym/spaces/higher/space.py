from __future__ import annotations

import functools
import inspect
from abc import abstractmethod
from logging import getLogger as get_logger
from typing import (Any, Callable, Dict, Generic, Iterable, List, Mapping,
                    Optional, Protocol, Sequence, Tuple, Type, TypeVar, Union,
                    cast)

import numpy as np

import gym
from gym import Space
from gym.envs.registration import EnvRegistry, EnvSpec
from gym.spaces import Box, Discrete

logger = get_logger(__name__)


T = TypeVar("T")
T_cov = TypeVar("T_cov", covariant=True)
T_cot = TypeVar("T_cot", contravariant=True)
Predicate = Callable[[T_cot], bool]
Shape = Tuple[int, ...]
DType = Union[np.dtype, Type]
Bound = Union[float, np.ndarray]
S_cov = TypeVar("S_cov", bound=Space, covariant=True)
B = TypeVar("B", bound=Box)
D = TypeVar("D", bound=Discrete)


class HigherSpace(Space[S_cov]):
    @abstractmethod
    def contains(self, x: Any) -> bool:
        """Returns wether `x` is a Space that is described by this space."""

    @abstractmethod
    def sample(self) -> S_cov:
        """Samples a space from this space of spaces."""
