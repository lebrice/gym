from __future__ import annotations

from typing import (
    Callable,
    TypeVar,
    Generic,
    Optional,
    Sequence,
    Iterable,
    Mapping,
    Type,
)
import typing
if typing.TYPE_CHECKING:
    from .wrappers import FilteredSpace, TransformedSpace
    from .predicates import Predicate
import numpy as np

from gym.utils import seeding

T_cov = TypeVar("T_cov", covariant=True)
V_cov = TypeVar("V_cov", covariant=True)


class Space(Generic[T_cov]):
    """Defines the observation and action spaces, so you can write generic
    code that applies to any Env. For example, you can choose a random
    action.

    WARNING - Custom observation & action spaces can inherit from the `Space`
    class. However, most use-cases should be covered by the existing space
    classes (e.g. `Box`, `Discrete`, etc...), and container classes (`Tuple` &
    `Dict`). Note that parametrized probability distributions (through the
    `sample()` method), and batching functions (in `gym.vector.VectorEnv`), are
    only well-defined for instances of spaces provided in gym by default.
    Moreover, some implementations of Reinforcement Learning algorithms might
    not handle custom spaces properly. Use custom spaces with care.
    """

    def __init__(
        self,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[Type | str] = None,
        seed: Optional[int] = None,
    ):
        import numpy as np  # noqa ## takes about 300-400ms to import, so we load lazily

        self._shape = None if shape is None else tuple(shape)
        self.dtype = None if dtype is None else np.dtype(dtype)
        self._np_random = None
        if seed is not None:
            self.seed(seed)

    @property
    def np_random(self) -> seeding.RandomNumberGenerator:
        """Lazily seed the rng since this is expensive and only needed if
        sampling from this space.
        """
        if self._np_random is None:
            self.seed()

        return self._np_random  # type: ignore  ## self.seed() call guarantees right type.

    @property
    def shape(self) -> Optional[tuple[int, ...]]:
        """Return the shape of the space as an immutable property"""
        return self._shape

    def sample(self) -> T_cov:
        """Randomly sample an element of this space. Can be
        uniform or non-uniform sampling based on boundedness of space."""
        raise NotImplementedError

    def seed(self, seed: Optional[int] = None) -> list:
        """Seed the PRNG of this space."""
        self._np_random, seed = seeding.np_random(seed)
        return [seed]

    def contains(self, x) -> bool:
        """
        Return boolean specifying if x is a valid
        member of this space
        """
        raise NotImplementedError

    def __contains__(self, x) -> bool:
        return self.contains(x)

    def __setstate__(self, state: Iterable | Mapping):
        # Don't mutate the original state
        state = dict(state)

        # Allow for loading of legacy states.
        # See:
        #   https://github.com/openai/gym/pull/2397 -- shape
        #   https://github.com/openai/gym/pull/1913 -- np_random
        #
        if "shape" in state:
            state["_shape"] = state["shape"]
            del state["shape"]
        if "np_random" in state:
            state["_np_random"] = state["np_random"]
            del state["np_random"]

        # Update our state
        self.__dict__.update(state)

    def to_jsonable(self, sample_n: Sequence[T_cov]) -> list:
        """Convert a batch of samples from this space to a JSONable data type."""
        # By default, assume identity is JSONable
        return list(sample_n)

    def from_jsonable(self, sample_n: list) -> list[T_cov]:
        """Convert a JSONable data type to a batch of samples from this space."""
        # By default, assume identity is JSONable
        return sample_n

    def where(self, *assumptions: Predicate[T_cov]) -> FilteredSpace[T_cov]:
        """Adds assumptions to this space, restricting the kind of samples which are considered
        within it.

        ```python
        space: Space[Discrete] = Discretes().where(lambda n: n % 2 == 0)

        assert Discrete(2) in space
        assert Discrete(3) not in space
        ```
        """
        from .wrappers import FilteredSpace 
        return FilteredSpace(self, predicates=list(assumptions))

    def map(self, *transforms: Callable[[T_cov], V_cov]) -> "TransformedSpace[V_cov]":
        """IDEA:
        Adds a transformation on top of this space.
        
        The transformation must be invertible for the `contains` method of the resulting space to
        work. A good way of making sure this is possible is to use the members of the built-in
        `operators` package.

        ```python
        space: Discrete = Discretes().map(lambda x: x * 2)

        a = Discrete(10)
        b = Discrete(10).map(lambda x: x * 2)
        assert 5 in a
        assert 5 in b  # idea

        assert 11 not in a
        assert 11 in b  # IDEA: if the transformation is reversible, we can do this. 
        ```
        """
        from .wrappers import TransformedSpace
        transform: Callable[[T_cov], V_cov] = transforms[0] if len(transforms) == 1 else Compose(transforms)
        return TransformedSpace(self, transform=transform)


from typing import List
class Compose(List[Callable]):
    def __call__(self, input):
        out = input
        for transform in self:
            out = transform(out)
        return out
