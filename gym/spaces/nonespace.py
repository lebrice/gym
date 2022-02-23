"""Space of None."""
from typing import Any, Optional, Sequence, Type

from gym.spaces.space import Space


class NoneSpace(Space[None]):
    def __init__(
        self, shape=None, dtype=None, seed=None,
    ):
        super().__init__(shape=None, dtype=None, seed=None)

    def contains(self, x: Any) -> bool:
        return x is None

    def sample(self) -> None:
        return None
