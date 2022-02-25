from typing import Optional, SupportsFloat, Tuple, Type, Union
import numpy as np
from gym.spaces.box import Box
from gym.spaces.space import Space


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
        if len(self.shape) not in {2, 3, 4}:
            raise RuntimeError(
                f"Can only create ImageSpaces when shape has 2, 3 or 4 dimensions."
            )

    def contains(self, x) -> bool:
        if "Tensor" in type(x).__qualname__:
            return super().contains(x.detach().cpu().numpy())
        return super().contains(x)

    @property
    def batch_size(self) -> Optional[int]:
        return self.shape[0] if len(self.shape) == 4 else None

    @property
    def channels(self) -> Optional[int]:
        if len(self.shape) == 2:
            return None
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
        if len(self.shape) == 2:
            return "HW"
        format = "HWC" if self.is_channels_first else "CHW"
        if self.batch_size is not None:
            format = "N" + format
        return format


from PIL.Image import Image as PILImage
import PIL.Image


class PILImages(Space[PILImage]):
    """ NOTE: Not inheriting from Box, since this returns PIL Images, not arrays."""

    def __init__(
        self,
        low: Union[SupportsFloat, np.ndarray],
        high: Union[SupportsFloat, np.ndarray],
        shape: Union[Tuple[int, int], Tuple[int, int, int], Tuple[int, int, int, int]],
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(seed=seed)
        if len(shape) == 2:
            # TODO: no channels is annoying but does exist.
            pass
        self.box = ImageSpace(low=low, high=high, shape=shape, seed=seed)

    def sample(self) -> PILImage:
        image_array = self.box.sample()
        if image_array.dtype != np.uint8:
            image_array = (image_array * 255).astype(np.uint8)
        return PIL.Image.fromarray(image_array)

    def contains(self, x) -> bool:
        if not isinstance(x, PIL.Image.Image):
            return False
        img_array = np.array(x)
        return self.box.contains(img_array)
