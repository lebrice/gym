from __future__ import annotations

import copy
import functools
import inspect
from dataclasses import dataclass
from functools import singledispatch
from logging import getLogger as get_logger
from typing import (Dict, Iterable, Mapping, Optional, Protocol, Tuple, Type,
                    TypeVar, Union)

import numpy as np

import gym
import gym.envs.registration
from gym import Space
from gym.envs.registration import EnvRegistry, EnvSpec
from gym.error import Error as GymError
from gym.spaces import Box, Discrete

from ..predicates import Predicate
from .space import HigherSpace

logger = get_logger(__name__)

S_cov = TypeVar("S_cov", bound=Space, covariant=True)


_known_spaces: Dict[str, "SpacesSpec"] = {}


@singledispatch
def fits(
    space_or_predicate: Union[HigherSpace[S_cov], Predicate[S_cov], None],
    v: Optional[S_cov],
) -> bool:
    if space_or_predicate is None:
        return True
    if isinstance(space_or_predicate, HigherSpace):
        return v in space_or_predicate
    assert callable(space_or_predicate)
    assert v is not None
    return space_or_predicate(v)


class ObjectWithSpaces(Protocol):
    observation_space: Union[Space, Predicate[Space]]
    action_space: Union[Space, Predicate[Space]]


@dataclass(frozen=True)
class SpacesSpec:
    observation_space: Space
    action_space: Space
    reward_space: Optional[Space]


@fits.register(SpacesSpec)
def _(space_spec: SpacesSpec, item: Union[gym.Env, SpacesSpec]) -> bool:
    return (
        fits(space_spec.observation_space, item.observation_space)
        and fits(space_spec.action_space, item.action_space)
        and fits(space_spec.reward_space, getattr(item, "reward_space", None))
    )


class SpacesRegistry(Mapping[str, SpacesSpec]):
    def __init__(
        self, env_registry: EnvRegistry = gym.envs.registration.registry
    ) -> None:
        super().__init__()
        self._env_registry = env_registry

    def keys(self):
        return self._env_registry.env_specs.keys()

    def __iter__(self) -> Iterable[str]:
        return iter(self._env_registry.env_specs.keys())

    def __len__(self):
        return len(self._env_registry.env_specs.keys())

    def __getitem__(self, env_id: str) -> Optional[SpacesSpec]:
        """ Retrieves the space spec for environment with the given id."""
        if not isinstance(env_id, str):
            raise KeyError(
                f"Expected key to be an environment id (a str), got {env_id}."
            )
        try:
            env_spec = self._env_registry.spec(env_id)
        except GymError as err:
            raise KeyError(f"Unable to get spec from registry: {err}")
        global _known_spaces
        spaces = self.try_get_space_spec(env_spec)
        if spaces:
            logger.debug(f"Registering the spaces for env_id {env_id}.")
            _known_spaces[env_id] = spaces
        return spaces

    def try_get_space_spec(self, env_spec: EnvSpec) -> Optional[SpacesSpec]:
        # Create a temporary env, which might be a bit expensive.
        global _known_spaces
        # TODO: Double-check that this only executes the conditions that are required, and not all 3
        return (
            _known_spaces.get(env_spec.id)
            or self._get_spaces_from_entry_point(env_spec)
            or self._get_spaces_from_temp_env(env_spec)
        )

    def _get_spaces_from_entry_point(self, env_spec: EnvSpec) -> Optional[SpacesSpec]:
        # NOTE: As an intermediate, it might be possible for some envs to just set the
        # observation/action spaces as class variables, right? since they won't change and are the
        # same for all envs, right?
        entry_point = env_spec.entry_point
        env_class: Optional[Type[gym.Env]] = None
        if inspect.isclass(entry_point) and issubclass(entry_point, gym.Env):
            env_class = entry_point
        elif (
            isinstance(entry_point, functools.partial)
            and inspect.isclass(entry_point.func)
            and issubclass(entry_point.func, gym.Env)
        ):
            env_class = entry_point.func
        if env_class is not None:
            if hasattr(env_class, "observation_space") and hasattr(
                env_class, "action_space"
            ):
                spaces = SpacesSpec(
                    observation_space=copy.deepcopy(env_class.observation_space),
                    action_space=copy.deepcopy(env_class.action_space),
                    reward_space=copy.deepcopy(
                        getattr(env_class, "reward_space", None)
                    ),
                )
                return spaces

    def _get_spaces_from_temp_env(self, env_spec: EnvSpec) -> Optional[SpacesSpec]:
        try:
            env = env_spec.make()
        except Exception as exc:
            logger.error(f"Couldn't check spaces of env id {env_spec.id}: {exc}")
            return None

        # NOTE: Might need to deepcopy the spaces, so that we can delete the env?
        spaces = SpacesSpec(
            observation_space=copy.deepcopy(env.observation_space),
            action_space=copy.deepcopy(env.action_space),
            reward_space=copy.deepcopy(getattr(env, "reward_space", None)),
        )
        env.close()
        del env
        return spaces
