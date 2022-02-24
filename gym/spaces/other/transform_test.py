import itertools

from gym.spaces.multi_discrete import MultiDiscrete
from .transform import TransformedSpace, Multiply, Add, Subtract, Divide
from gym.spaces import Discrete, Box, Space
import numpy as np


def test_map():
    s = Box(0, 1).map(lambda v: v + 1)
    assert any(s.sample() > 1.0 for _ in range(10))


def test_map_with_inverse():
    s = Box(0, 1).map(lambda v: v + 1, lambda v: v - 1)
    assert any(s.sample() > 1.0 for _ in range(10))
    assert 1.5 in s


def test_discrete_map_with_inverse():
    s = Discrete(10).map(lambda v: v * 0.5, lambda v: int(v * 2))
    assert any(s.sample() > 1.0 for _ in range(10))
    assert 1.5 in s
    assert 4.5 in s
    assert 5.0 not in s
    assert 5.5 not in s



def test_add_to_box():
    assert Box(0, 1) + 1 == Box(1, 2)


def test_add_to_discrete():
    assert Discrete(10) + 10 == Discrete(20, start=10)


def test_add_box_override():
    assert Box(0, 1) + 1 == Box(1, 2)


def test_add_discrete_override():
    assert Discrete(10) + 10 == Discrete(20, start=10)


def test_multiply_box():
    s = Box(0, 1) * 5
    assert any(s.sample() > 1 for _ in range(10))


def test_multiply_discrete():
    s = Discrete(10) * 5
    samples = [s.sample() for _ in range(10)]
    assert all(0 <= v < 50 and v % 5 == 0 for v in samples), samples


def test_mul_box_override():
    assert Box(0, 1) * 5 == Box(0, 5)
    assert Box(1, 7) * 5 == Box(5, 35)


def test_subtract_box():
    assert Box(0, 1) - 1 == Box(-1, 0)


def test_subtract_discrete():
    assert Discrete(10) - 3 == Discrete(7, start=-3)


def test_rsubtract_box():
    assert 10 - Box(0, 1) == Box(9, 10)


def test_rsubtract_discrete():
    assert 5 - Discrete(3) == Discrete(n=5, start=2)


def test_add_array_to_box():
    assert Box(0, 1) + np.arange(3) == Box(low=np.arange(3), high=np.arange(3) + 1)


def test_subtract_array_from_box():
    assert Box(0, 1) - np.arange(3) == Box(low=-np.arange(3), high=1 - np.arange(3))
