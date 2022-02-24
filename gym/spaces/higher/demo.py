from typing import Any, Type, TypeVar
from gym.spaces import Box, Discrete

# Box: Space[float]
0.5 in Box(0, 1)  # -> True
Box(0, 1).sample()  # -> 0.234123123
# Discrete: Space[int]

# ---- IDEA: higher-level spaces:
# Envs: Space[Env]
#
# Boxes: Space[Box]
# Discretes: Space[Discrete]
# ----
