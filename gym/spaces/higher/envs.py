"""Space of environments."""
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
from gym.spaces.space import Space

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

E = TypeVar("E", bound=gym.Env, covariant=True)
HigherSpace = Space
from ..predicates import MatchesProperties
from .spaces_registry import SpacesRegistry


class EnvSpace(Space[E], MatchesProperties):
    def __init__(
        self,
        observation_space: Union[HigherSpace, Predicate[Space]] = None,
        action_space: Union[HigherSpace, Predicate[Space]] = None,
        reward_space: Union[HigherSpace, Predicate[Space]] = None,
        env_registry: EnvRegistry = gym.envs.registration.registry,
        space_registry: SpacesRegistry = None,
        seed: int = None,
    ):
        super().__init__(dtype=None, seed=seed)
        self.observation_space = observation_space
        self.action_space = action_space
        self.reward_space = reward_space
        self.env_registry = env_registry
        self.space_registry = (
            space_registry if space_registry is not None else SpacesRegistry()
        )

    def contains(self, x: E) -> bool:
        if not isinstance(x, gym.Env):
            return False
        return self._fits_predicates(x)

    def _fits_predicates(self, x: ObjectWithSpaces) -> bool:
        obs_space = x.observation_space
        act_space = x.action_space
        rew_space = getattr(x, "reward_space", None)
        return all(
            self_space is None or x_space in self_space
            for self_space, x_space in [
                (self.observation_space, obs_space),
                (self.action_space, act_space),
                (self.reward_space, rew_space),
            ]
        )

    def sample(self) -> E:
        # IDEA: Could check within the registry, all the envs that match the assumptions, and then
        # sample one env at random?
        env_spec = self.np_random.choice(self.compatible_envs())  # type: ignore
        return env_spec.make()

    @property
    def _spaces(self) -> SpacesSpec:
        return SpacesSpec(
            observation_space=self.observation_space,
            action_space=self.action_space,
            reward_space=self.reward_space,
        )

    def compatible_envs(self) -> List[EnvSpec]:
        """Returns a list of the specs of all the known environmets that fit within this space.

        Returns
        -------
        Dict[str, EnvSpec]
            Dict mapping from env id to environment spec.
        """
        compatible_env_specs: List[EnvSpec] = []
        env_spec: gym.envs.registration.EnvSpec
        for env_spec in self.env_registry.all():
            spaces = self.space_registry.get(env_spec.id)
            if spaces and self._fits_predicates(spaces):
                compatible_env_specs.append(env_spec)
            # NOTE: We could also do something a bit different here, like check if a transformerd
        return compatible_env_specs
