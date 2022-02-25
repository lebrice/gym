from abc import ABC, abstractmethod
import functools
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Optional,
    Sequence,
    TypeVar,
    Union,
    overload,
)

import numpy as np

from gym.spaces.space import Space

A = TypeVar("A")
B = TypeVar("B")

# TODO: Type-hinting this is a bit tricky.


class UnionSpace(Space[Union[A, B]]):
    """ Union of different spaces.
    
    When sampling, chooses a space from `spaces` according to the `probabilities` argument if
    passed, otherwise samples from one of the spaces, uniformly.
    """

    def __init__(
        self,
        *spaces: Union[Space[A], Space[B]],
        probabilities: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        sample_from_index: Optional[int] = None,
    ):
        super().__init__(seed=seed)
        self.spaces = spaces
        self._ntypes = len(self.spaces)
        if sample_from_index is not None:
            if probabilities is not None:
                raise RuntimeError(
                    f"Can only use one of `sample_from_index` and `probabilities."
                )
            probabilities = [
                1.0 if i == sample_from_index else 0.0 for i in range(self._ntypes)
            ]
        self.probabilities = list(probabilities or np.ones(self._ntypes) / self._ntypes)

    def sample(self) -> Union[A, B]:
        selected_space_index = self.np_random.choice(self._ntypes, p=self.probabilities)
        return self.spaces[selected_space_index].sample()

    def contains(self, x: Any) -> bool:
        return any(x in space for space in self.spaces)


T_cov = TypeVar("T_cov", covariant=True)
from .nonespace import NoneSpace


class OptionalSpace(UnionSpace[T_cov, None]):
    def __init__(
        self,
        space: Space[T_cov],
        probabilities: Sequence[float] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(space, NoneSpace(), probabilities=probabilities, seed=seed)


class IntersectionSpace(Space[T_cov], ABC):
    def __init__(
        self, *spaces: Union[Space[T_cov], Space[T_cov]], seed: Optional[int] = None
    ):
        super().__init__(seed=seed)
        self.spaces = spaces
        self._ntypes = len(self.spaces)

    @abstractmethod
    def sample(self) -> T_cov:
        raise NotImplementedError(
            f"Need to implement this method to sample an intersection of the spaces {self.spaces}"
        )

    def contains(self, x: Any) -> bool:
        return all(x in space for space in self.spaces)


from gym.vector.utils.shared_memory import (
    create_shared_memory,
    read_from_shared_memory,
    write_to_shared_memory,
)

import multiprocessing as mp

from gym.spaces.dict import Dict as DictSpace
from gym.spaces.discrete import Discrete


@create_shared_memory.register
def _create_union_shared_memory(space: UnionSpace, n: int = 1, ctx=mp):
    # IDEA: We could reuse some shared memory between different items in the tuple!
    # TODO: DO we do N different writeable tuples of shared memories?
    # (so that they can be written to at the same time by different processes)? or just T different
    # N-length arrays? (simpler but dumber?)
    n_types = len(space.spaces)
    index_space = Discrete(n_types)
    spaces = {str(i): space_i for i, space_i in enumerate(space.spaces)}
    spaces["index"] = index_space
    return create_shared_memory(DictSpace(spaces), n=n, ctx=ctx)


@read_from_shared_memory.register
def _read_from_union_shared_memory(
    space: UnionSpace, shared_memory: Dict[str, Any], n: int = 1
) -> List:
    indices = read_from_shared_memory(shared_memory["index"], n=n)
    n_types = len(space.spaces)
    values_keys = [str(i) for i in range(n_types)]

    result = [None for _ in range(n)]
    for key in values_keys:
        key_space_index = int(key)
        shared_mem_samples = read_from_shared_memory(shared_memory[key], n=n)
        for index, value_space_index in enumerate(indices):
            if value_space_index == key_space_index:
                result[index] = shared_mem_samples[index]
    return result
    # raise NotImplementedError(
    #     "This doesn't read at a given index like I expected it to."
    # )
