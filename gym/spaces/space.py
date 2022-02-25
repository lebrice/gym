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
    Union,
)
import typing

if typing.TYPE_CHECKING:
    from .transform import FilteredSpace, Transform, TransformedSpace
    from .filter import Predicate
import numpy as np

from gym.utils import seeding

V = TypeVar("V")
T_cov = TypeVar("T_cov", covariant=True)
V_cov = TypeVar("V_cov", covariant=True)

from typing import List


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

    def __call__(self, value) -> bool:
        return self.contains(value)

    def where(self, *assumptions: Predicate[T_cov]) -> FilteredSpace[T_cov]:
        """Adds assumptions to this space, restricting the kind of samples which are considered
        within it.

        ```python
        space: Space[Discrete] = Discretes().where(lambda n: n % 2 == 0)

        assert Discrete(2) in space
        assert Discrete(3) not in space
        ```
        """
        from gym.spaces.other.filter import FilteredSpace

        return FilteredSpace(self, predicates=list(assumptions))

    def map(
        self,
        transform: Callable[[T_cov], V] | Sequence[Callable],
        inverse_transforms: Callable[[V], T_cov] | Sequence[Callable] | None = None,
    ) -> "TransformedSpace[V]":
        """ Returns a space which applies a transformation to the samples of this space.
        
        >>> from gym.spaces import Box, Discrete
        >>> space = Box(0, 1, seed=123).map(lambda x: x * 2 + 1)
        >>> space.sample()
        2.3647037744522095
        
        NOTE: For the `__contains__` method of the resulting space to work, you have to either:
        - Pass a value for the `inverse_transform` argument, OR
        - Pass a callable to `transform` that has an `__invert__` method defined.
        
        A good way of making sure this is possible is to use the members of the built-in
        `operators` package.

        >>> from gym.spaces import Discrete
        >>> a = Discrete(10)
        >>> b = Discrete(10).map(lambda x: x * 2, lambda y: y // 2)
        >>> 6 in a
        True
        >>> 6 in b
        True
        >>> 12 in a
        False
        >>> 12 in b
        True
        
        Applying multiple transforms:
        
        >>> from gym.spaces.transform import Compose
        >>> s = Box(0, 1, seed=123).map(Compose([lambda x: x + 1, lambda x: x * 2]))
        >>> s.sample()
        3.3647037744522095

        """
        from gym.spaces.other.transform import TransformedSpace, Compose

        if not callable(transform):
            raise RuntimeError("Arg to `map` needs to be a callable.")

        if inverse_transforms and not callable(inverse_transforms):
            raise RuntimeError(
                "inverse_transforms needs to either be None or a callable."
            )
        return TransformedSpace(
            self, transform=transform, inverse_transform=inverse_transforms
        )


class SpaceWrapper(Space[T_cov]):
    """Base class for wrapper around spaces."""

    def __init__(
        self,
        space: Space,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[Type | str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(
            shape=shape if shape is not None else space.shape,
            dtype=dtype or space.dtype,
            seed=seed,
        )
        self.space = space

    def __getattr__(self, attr: str):
        if attr.startswith("_"):
            raise AttributeError(f"Attempted to get missing private attribute '{attr}'")
        return getattr(self.space, attr)

    def seed(self, seed: Optional[int] = None):
        """Seed the rng of the wrapped space."""
        return self.space.seed(seed)

    def sample(self) -> T_cov:
        """Take a sample from the wrapped space."""
        return self.space.sample()

    def contains(self, x) -> bool:
        """Checks if the wrapped space contains this sample."""
        return self.space.contains(x)

    def __str__(self):
        return f"<{type(self).__name__}{self.space}>"

    def __repr__(self) -> str:
        return str(self)

    def to_jsonable(self, sample_n):
        """Convert a batch of samples from this space to a JSONable data type."""
        return self.space.to_jsonable(sample_n)

    def from_jsonable(self, sample_n):
        """Convert a JSONable data type to a batch of samples from this space."""
        return self.space.from_jsonable(sample_n)
