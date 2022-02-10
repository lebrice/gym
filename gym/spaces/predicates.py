from typing import TypeVar, Optional
from typing import Protocol
    
T_cot = TypeVar("T_cot", contravariant=True)
T = TypeVar("T")


class Predicate(Protocol[T_cot]):
    def __call__(self, value: T_cot) -> bool:
        ...


class MatchesProperties(Predicate[T_cot]):
    """
    NOTE:
    - If a predicate for a given attribute is `None`, then it isn't checked.
    """

    def __init__(self, **attributes_to_predicates: Optional[Predicate]):
        self.attributes_to_predicates = attributes_to_predicates

    def __call__(self, x: T_cot) -> bool:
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
