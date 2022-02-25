from typing import Optional

import numpy as np
from .space import Space


class Discrete(Space[int]):
    r"""A discrete space in :math:`\{ 0, 1, \\dots, n-1 \}`.

    A start value can be optionally specified to shift the range
    to :math:`\{ a, a+1, \\dots, a+n-1 \}`.

    Example::

        >>> space = Discrete(2)
        >>> space = Discrete(3, start=-1)  # {-1, 0, 1}

    """

    def __init__(self, n: int, seed: Optional[int] = None, start: int = 0):
        assert n > 0, "n (counts) have to be positive"
        assert isinstance(start, (int, np.integer))
        self.n = int(n)
        self.start = int(start)
        super().__init__((), np.int64, seed)

    def sample(self) -> int:
        return self.start + self.np_random.randint(self.n)

    def contains(self, x) -> bool:
        if isinstance(x, int):
            as_int = x
        elif isinstance(x, (np.generic, np.ndarray)) and (
            x.dtype.char in np.typecodes["AllInteger"] and x.shape == ()
        ):
            as_int = int(x)  # type: ignore
        else:
            return False
        return self.start <= as_int < self.start + self.n

    def __repr__(self) -> str:
        if self.start != 0:
            return "Discrete(%d, start=%d)" % (self.n, self.start)
        return "Discrete(%d)" % self.n

    def __eq__(self, other) -> bool:
        return (
            isinstance(other, Discrete)
            and self.n == other.n
            and self.start == other.start
        )

    def __add__(self, other):
        if not isinstance(other, (int, float, np.ndarray)):
            return NotImplemented
        if isinstance(other, int):
            return type(self)(n=self.n + other, start=self.start + other)
        from .transform import Add

        return self.map(Add(other))

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        if not isinstance(other, (int, float, np.ndarray)):
            return NotImplemented
        if isinstance(other, int):
            return type(self)(n=self.n - other, start=self.start - other)
        from .transform import Subtract

        return self.map(Subtract(other))

    def __rsub__(self, other):
        # e.g. 10 - Discrete(5, start=1) -> Discrete(9, start=5)
        if not isinstance(other, (int, float, np.ndarray)):
            return NotImplemented
        # e.g. 10 - Discrete(4, start=1) -> Discrete(9, start=6)
        if isinstance(other, int):
            return type(self)(n=other - self.start, start=other - self.n)
        # TODO: Double-check that this makes sense.
        from .transform import Add

        return (-self).map(Add(other))

    def __neg__(self):
        return type(self)(n=-self.n, start=-self.start)

    def __mul__(self, other):
        if not isinstance(other, (int, float, np.ndarray)):
            return NotImplemented
        from gym.spaces.other.transform import Multiply

        return self.map(Multiply(other))

    def __rmul__(self, other):
        if not isinstance(other, (int, float, np.ndarray)):
            return NotImplemented
        return self * other
