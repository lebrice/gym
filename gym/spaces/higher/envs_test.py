from typing import Callable, Tuple

import numpy as np

import gym
from gym import Env, Space

from .boxes import Boxes
from .discretes import Discretes
from .envs import Envs


def test_env_in_space():
    algo_space: Space[Env] = Envs(
        observation_space=Boxes(shape=lambda shape: np.prod(shape) < 100),
        action_space=Discretes(),
    )
    cartpole = gym.make("CartPole-v1")
    assert cartpole in algo_space

    unsupported_env = gym.make("Pendulum-v1")
    assert unsupported_env not in algo_space


from gym.spaces import Box, Discrete, Space

# Box: Space[np.ndarray]
# Discrete: Space[int]

# ---- IDEA: higher-level spaces:
# Envs: Space[Env]
#
# Boxes: Space[Box]
# Discretes: Space[Discrete]
# ----


def test_sample_from_env_space():
    """IDEA: sample one of the environments that matches the specification!"""
    space_of_envs: Space[Env] = Envs(
        observation_space=Boxes(shape=lambda shape: np.prod(shape) < 100),
        action_space=Discretes(n=lambda n: n <= 10),
    )

    cartpole = gym.make("CartPole-v1")
    assert cartpole in space_of_envs

    unsupported_env = gym.make("Pendulum-v1")
    assert unsupported_env not in space_of_envs

    eligible_env = space_of_envs.sample()
    assert isinstance(eligible_env, gym.Env)
    assert eligible_env in space_of_envs


from .union import UnionSpace


def test_union():
    space = UnionSpace(Box(0, 1), Discrete(10))
    assert 0.5 in space
    assert 4 in space

    samples = [space.sample() for _ in range(100)]
    assert not all(isinstance(sample, int) for sample in samples)
    assert not all(isinstance(sample, float) for sample in samples)


def test_where():
    s = Discrete(100).where(lambda v: v % 2 == 0)
    values = [s.sample() for _ in range(10)]
    assert all(0 <= v < 100 and v % 2 == 0 for v in values)
