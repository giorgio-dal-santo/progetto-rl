import gymnasium as gym
import numpy as np
from gymnasium import spaces

from thief import Thief


class MuseumHeistEnv(gym.Env):
    """
    Museum Heist environment.

    One step = one minute.

    Action:
        Room selected by the surveillance camera.

    Alert state:
        None  = painting has not been reported missing.
        Room  = painting detected missing in that room.

    Reward (guard):
        +1 = thief caught
        -1 = thief escapes with painting
         0 = episode continues

    The environment supports both:
        1. State-independent SoftmaxGuard
        2. State-dependent StateDependentSoftmaxGuard
    """

    def __init__(
        self,
        museum,
        beta=2.0,
        start=None,
        target=None,
        max_steps=500
    ):
        super().__init__()

        self.museum = museum
        self.thief = Thief(museum, beta)

        self.fixed_start = start
        self.fixed_target = target

        self.max_steps = max_steps

        self.action_space = spaces.Discrete(
            museum.n_rooms
        )

        # Observation contains:
        # 0 = no alert
        # 1..n_rooms = alert in corresponding room
        self.observation_space = spaces.Discrete(
            museum.n_rooms + 1
        )

    # ========================================================
    # RESET
    # ========================================================

    def reset(self, *, seed=None, options=None):

        super().reset(seed=seed)

        rooms = np.arange(self.museum.n_rooms)

        # Random initial room.
        self.start = self.fixed_start

        if self.start is None:
            candidates = rooms[rooms != self.fixed_target]
            self.start = int(self.np_random.choice(candidates))

        # Random target room.
        self.target = self.fixed_target

        if self.target is None:
            candidates = rooms[rooms != self.start]
            self.target = int(self.np_random.choice(candidates))

        assert self.start != self.target

        # Thief state.
        self.position = self.start
        self.stolen = False
        self.escaped = False

        # Alert state.
        self.painting_stolen = False
        self.alert_room = None
        self.alert_detected = False

        # Surveillance history.
        self.t = 0

        self.last_seen = np.full(
            self.museum.n_rooms,
            -np.inf
        )

        return self._observation(), self._info(None)

    # ========================================================
    # OBSERVATION
    # ========================================================

    def _observation(self):

        if self.alert_room is None:
            return 0

        return self.alert_room + 1

    # ========================================================
    # STEP
    # ========================================================

    def step(self, action):

        action = int(action)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid camera room: {action}")

        self.t += 1

        reward = 0.0
        terminated = False
        outcome = None

        # ----------------------------------------------------
        # 1. THIEF MOVEMENT
        # ----------------------------------------------------

        # The thief moves before the camera selection is revealed.
        if not self.escaped:

            goal = self.start if self.stolen else self.target

            self.position = self.thief.next_room(
                self.position,
                goal,
                self.last_seen,
                self.t,
                self.np_random
            )

        # ----------------------------------------------------
        # 2. CAMERA SURVEILLANCE AND CATCHING
        # ----------------------------------------------------

        if not self.escaped and action == self.position:

            reward = 1.0
            terminated = True
            outcome = "caught"

        # ----------------------------------------------------
        # 3. STEALING THE PAINTING
        # ----------------------------------------------------

        elif not self.escaped:

            if not self.stolen and self.position == self.target:

                self.stolen = True
                self.painting_stolen = True

            # ------------------------------------------------
            # 4. THIEF ESCAPES
            # ------------------------------------------------

            elif self.stolen and self.position == self.start:

                self.escaped = True
                self.position = None

                reward = -1.0
                outcome = "escaped"

        # ----------------------------------------------------
        # 5. ALERT DETECTION
        # ----------------------------------------------------

        # The guard discovers the missing artwork when the
        # camera selects its original room after the theft.

        if self.painting_stolen and action == self.target:

            self.alert_room = self.target
            self.alert_detected = True

        # The alert persists after detection.

        # ----------------------------------------------------
        # 6. EPISODE TERMINATION AFTER ESCAPE
        # ----------------------------------------------------

        # If the thief has escaped, selecting the target room
        # means the guard discovers the missing artwork.
        if self.escaped and action == self.target:

            terminated = True
            outcome = "escaped"

        # ----------------------------------------------------
        # 7. UPDATE SURVEILLANCE HISTORY
        # ----------------------------------------------------

        self.last_seen[action] = self.t

        truncated = (
            not terminated
            and self.t >= self.max_steps
        )

        return (
            self._observation(),
            reward,
            terminated,
            truncated,
            self._info(outcome)
        )

    # ========================================================
    # INFORMATION
    # ========================================================

    def _info(self, outcome):

        return {
            "position": self.position,
            "start": self.start,
            "target": self.target,

            "stolen": self.stolen,
            "escaped": self.escaped,

            "painting_stolen": self.painting_stolen,

            "alert_room": self.alert_room,
            "alert_detected": self.alert_detected,

            "outcome": outcome,
            "round": self.t
        }
