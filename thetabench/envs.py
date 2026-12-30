import gymnasium as gym
from gymnasium import spaces
from gymnasium.error import ResetNeeded
import numpy as np
from .protocol import require


class Base(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, dim, actions):
        self.done = True
        self.action_space = spaces.Discrete(actions)
        self.observation_space = spaces.Box(-np.inf, np.inf, (dim,), dtype=np.float32)

    def start(self, seed, options, size):
        super().reset(seed=seed)
        require(not options or set(options) == {"index"}, "Unexpected reset option")
        i = (options or {}).get("index")
        if i is None:
            i = int(self.np_random.integers(size))
        require(type(i) is int and 0 <= i < size, "Invalid task index")
        self.done = False
        return i

    def check(self, action):
        if self.done:
            raise ResetNeeded("Reset before stepping")
        require(
            self.action_space.contains(action) and not isinstance(action, bool), "Invalid action"
        )
        return int(action)
