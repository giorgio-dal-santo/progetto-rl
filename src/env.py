import gymnasium as gym
import numpy as np
from gymnasium import spaces

from thief import Thief


class MuseumHeistEnv(gym.Env):
    """One step = one minute. Action = room shown on the screen.

    Reward (guard): +1 thief caught, -1 thief escapes with the painting, else 0.
    `terminated`: thief caught, or (after the escape) the camera selects the
    target room and the theft is discovered.
    The observation is a constant: the policy is stateless.
    """

    def __init__(self, museum, beta=2.0, start=None, target=None, max_steps=500):
        self.museum = museum
        self.thief = Thief(museum, beta)
        self.fixed_start, self.fixed_target = start, target
        self.max_steps = max_steps
        self.action_space = spaces.Discrete(museum.n_rooms)
        self.observation_space = spaces.Discrete(1)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rooms = np.arange(self.museum.n_rooms)
        self.start = self.fixed_start
        if self.start is None:
            self.start = int(self.np_random.choice(rooms[rooms != self.fixed_target]))
        self.target = self.fixed_target
        if self.target is None:
            self.target = int(self.np_random.choice(rooms[rooms != self.start]))
        assert self.start != self.target
        self.position = self.start
        self.stolen = self.escaped = False
        self.t = 0
        self.last_seen = np.full(self.museum.n_rooms, -np.inf)
        return 0, self._info(None)

    def step(self, action):
        action = int(action)
        self.t += 1
        reward, terminated, outcome = 0.0, False, None

        # Simultaneous move: the thief plans BEFORE knowing this round's camera.
        if not self.escaped:
            goal = self.start if self.stolen else self.target
            self.position = self.thief.next_room(
                self.position, goal, self.last_seen, self.t, self.np_random)

        if not self.escaped and action == self.position:
            reward, terminated, outcome = 1.0, True, "caught"
        elif not self.escaped:
            if not self.stolen and self.position == self.target:
                self.stolen = True
            elif self.stolen and self.position == self.start:
                self.escaped, self.position = True, None
                reward, outcome = -1.0, "escaped"

        if self.escaped and action == self.target:
            terminated = True                    # missing painting noticed

        self.last_seen[action] = self.t
        truncated = not terminated and self.t >= self.max_steps
        return 0, reward, terminated, truncated, self._info(outcome)

    def _info(self, outcome):
        return {"position": self.position, "start": self.start, "target": self.target,
                "stolen": self.stolen, "escaped": self.escaped, "outcome": outcome}
