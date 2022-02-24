from __future__ import annotations
from abc import abstractmethod
from typing import Callable, Generic, TypeVar, Optional, Sequence, Type, Union
from gym.spaces.space import Space
from typing import List
from gym.spaces.space import SpaceWrapper
from typing import TypeVar, Optional
from typing import Protocol

T_cot = TypeVar("T_cot", contravariant=True)
T = TypeVar("T")

Predicate = Callable[[T_cot], bool]
# class Predicate(Protocol[T_cot]):
#     def __call__(self, T_cot) -> bool:
#         ...
ValueOrPredicateOrSpace = Union[T, Space[T], Predicate[T]]


class MatchesProperties:
    """
    NOTE:
    - If a predicate for a given attribute is `None`, then it isn't checked.
    """

    def __init__(self, **attributes_to_predicates: Optional[ValueOrPredicateOrSpace]):
        self.attributes_to_predicates = attributes_to_predicates

    def __call__(self, x) -> bool:
        for attribute, predicate in self.attributes_to_predicates.items():
            if not hasattr(x, attribute):
                return False
            value = getattr(x, attribute)
            if predicate is None:
                continue
            assert callable(
                predicate
            ), f"Predicate should be callables, not {predicate}"
            if not predicate(value):
                return False
        return True


T_cov = TypeVar("T_cov", covariant=True)
V_cov = TypeVar("V_cov", covariant=True)
T_cov = TypeVar("T_cov", covariant=True)


class FilteredSpace(SpaceWrapper[T_cov]):
    """Adds assumptions (predicates) to a space, limiting the samples that are considered valid.

    ```python
    space: Space[Discrete] = Discretes().where(lambda n: n % 2 == 0)

    assert Discrete(2) in space
    assert Discrete(3) not in space
    ```
    """

    def __init__(self, space: Space[T_cov], predicates: List[Predicate[T_cov]]):
        super().__init__(space=space)
        self.space = space
        self.predicates = predicates

    def contains(self, x) -> bool:
        """Checks if the wrapped space contains this sample and if it fits all assumptions."""
        return self.space.contains(x) and all(
            predicate(x) for predicate in self.predicates
        )

    def sample(self, max_attempts=0) -> T_cov:
        sample = self.space.sample()
        attempts = 0

        while not all(pred(sample) for pred in self.predicates):
            sample = self.space.sample()
            attempts += 1
            if max_attempts and attempts == max_attempts:
                raise RuntimeError(
                    f"Unable to find a valid sample in fewer than {max_attempts} attempts."
                )
        return sample

    def where(self, *assumptions: Predicate[T_cov]) -> FilteredSpace[T_cov]:
        cls = type(self)
        return cls(self.space, assumptions=self.predicates + list(assumptions))

    def __repr__(self):
        return repr(self.space) + ".where(" + repr(self.predicates) + ")"
