import itertools
from .transform import TransformedSpace, Multiply, Add, Subtract, Divide
from gym.spaces import Discrete, Box, Space
import numpy as np


def test_map():
    s: Space[np.ndarray] = Box(0, 1)
    assert 0.5 in s
    s2 = s.map(lambda v: v + 1)
    assert any(s2.sample() > 1.0 for _ in range(10))


def test_map_with_inverse():
    s = Box(0, 1)
    assert 0.5 in s
    s2 = s.map(lambda v: v + 1)
    assert any(s2.sample() > 1.0 for _ in range(10))
