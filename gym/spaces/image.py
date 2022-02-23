from .space import Space
from .box import Box
from typing import Union, Sequence, Optional, Type, Any, Tuple


class ImageSpace(Box):
    def __init__(
        self,
        low: Union[float, Sequence[float]],
        high: Union[float, Sequence[float]],
        shape: Optional[Tuple[int, int, int]] = ...,
        dtype: Optional[Type[Any]] = ...,
    ) -> None:
        super().__init__(low, high, shape=shape, dtype=dtype)
        self.shape
