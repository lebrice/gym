from typing import Optional, SupportsFloat, Tuple, Type, Union

import numpy as np

from .box import Box


class ImageSpace(Box):
    def __init__(
        self,
       low: Union[SupportsFloat, np.ndarray],
        high: Union[SupportsFloat, np.ndarray],
        shape: Union[Tuple[int, int, int], Tuple[int, int, int, int]] = None,
        dtype: Type = np.float32,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(low, high, shape=shape, dtype=dtype)
        if len(self.shape) not in {3, 4}:
            raise RuntimeError(f"Can only create ImageSpaces when shape has 3 or 4 dimensions.")

    @property
    def batch_size(self) -> Optional[int]:
        return self.shape[0] if len(self.shape) == 4 else None

    @property
    def channels(self) -> int:
        return self.shape[self._format.index("C")]
    
    @property
    def height(self) -> int:
        return self.shape[self._format.index("H")]

    @property
    def width(self) -> int:
        return self.shape[self._format.index("W")]

    @property
    def is_channels_first(self) -> bool:
        raise NotImplementedError

    @property
    def _format(self) -> str:
        format = "HWC" if self.is_channels_first else "CHW"
        if self.batch_size is not None:
            format = "N" + format
        return format
