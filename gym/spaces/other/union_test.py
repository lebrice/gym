from gym.spaces.other.union import UnionSpace
from gym.spaces import Box, Discrete


def test_union():
    space = UnionSpace(Box(0, 1), Discrete(10), seed=123)
    assert 0.5 in space
    assert 4 in space

    samples = [space.sample() for _ in range(100)]
    assert not all(isinstance(sample, int) for sample in samples)
    assert not all(isinstance(sample, float) for sample in samples)
