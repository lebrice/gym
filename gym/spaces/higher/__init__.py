"""Higher-order spaces, where the samples are spaces.

This can be useful to describe the kind of environments where a given algorithm can be applied,
for instance.

```python
# Algorithm can be used with simple environments with small observation spaces and discrete
# actions:
algo_space: Space[Env] = EnvsWhere(
    observation_space=Boxes(shape=lambda shape: np.prod(shape) < 100),
    action_space=Discretes(n=lambda n: n < 10),
)

cartpole = gym.make("CartPole-v1")
assert cartpole in algo_space
```
"""
from .space import HigherSpace
from .boxes import Boxes
from .discretes import Discretes
from .envs import Envs