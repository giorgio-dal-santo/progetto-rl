
import numpy as np


# ============================================================
# 1. ORIGINAL AGENT: STATE-INDEPENDENT SOFTMAX GUARD
# ============================================================

class SoftmaxGuard:
    """
    Original guard policy.

    The guard uses one global Softmax distribution to choose
    which room to monitor, regardless of whether an alert exists.
    """

    def __init__(
        self,
        n_rooms,
        tau=0.7,
        lr=0.2,
        seed=None,
        baseline_lr=0.05
    ):
        self.n_rooms = n_rooms
        self.tau = tau
        self.lr = lr
        self.rng = np.random.default_rng(seed)

        self.theta = np.zeros(n_rooms)

        self.baseline = 0.0
        self.baseline_lr = baseline_lr

    def probabilities(self):
        logits = self.theta / self.tau
        logits -= np.max(logits)

        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)

    def act(self):
        p = self.probabilities()
        return int(self.rng.choice(self.n_rooms, p=p))

    def update(self, batch):
        """
        REINFORCE update.

        Each episode in batch contains:
            actions: camera-room choices
            G: total episode return
        """

        grad = np.zeros(self.n_rooms)

        for episode in batch:
            actions = episode["actions"]
            G = episode["G"]

            advantage = G - self.baseline

            counts = np.bincount(
                actions,
                minlength=self.n_rooms
            )

            p = self.probabilities()
            grad += advantage * (
                counts - len(actions) * p
            ) / self.tau

        if batch:
            grad /= len(batch)
            self.theta += self.lr * grad

            mean_return = np.mean([
                episode["G"] for episode in batch
            ])

            self.baseline += self.baseline_lr * (
                mean_return - self.baseline
            )


# ============================================================
# 2. NEW AGENT: STATE-DEPENDENT SOFTMAX GUARD
# ============================================================

class StateDependentSoftmaxGuard:
    """
    State-dependent guard policy.

    Alert states:
        None  : no alert
        r     : theft detected in room r

    The guard learns a separate camera-selection distribution
    for each possible alert state.
    """

    def __init__(
        self,
        n_rooms,
        tau=0.7,
        lr=0.2,
        seed=None,
        baseline_lr=0.05
    ):
        self.n_rooms = n_rooms
        self.n_states = n_rooms + 1

        self.tau = tau
        self.lr = lr
        self.rng = np.random.default_rng(seed)

        # Row 0: no alert.
        # Row r+1: alert in room r.
        self.theta = np.zeros(
            (self.n_states, self.n_rooms)
        )

        self.baseline = 0.0
        self.baseline_lr = baseline_lr

    def state_index(self, alert_room):
        if alert_room is None:
            return 0

        return int(alert_room) + 1

    def probabilities(self, alert_room):
        s = self.state_index(alert_room)

        logits = self.theta[s] / self.tau
        logits -= np.max(logits)

        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits)

    def act(self, alert_room):
        p = self.probabilities(alert_room)

        return int(
            self.rng.choice(self.n_rooms, p=p)
        )

    def update(self, batch):
        """
        REINFORCE update separately for each alert state.

        Each episode contains:
            states: alert state before each camera decision
            actions: camera-room choices
            G: total episode return
        """

        grad = np.zeros_like(self.theta)

        for episode in batch:
            states = episode["states"]
            actions = episode["actions"]
            G = episode["G"]

            advantage = G - self.baseline

            # Update only the states visited in this episode.
            for alert_room in set(states):
                s = self.state_index(alert_room)

                state_actions = [
                    action
                    for state, action in zip(states, actions)
                    if state == alert_room
                ]

                counts = np.bincount(
                    state_actions,
                    minlength=self.n_rooms
                )

                n = len(state_actions)
                p = self.probabilities(alert_room)

                grad[s] += (
                    advantage * (counts - n * p)
                    / self.tau
                )

        if batch:
            grad /= len(batch)
            self.theta += self.lr * grad

            mean_return = np.mean([
                episode["G"] for episode in batch
            ])

            self.baseline += self.baseline_lr * (
                mean_return - self.baseline
            )


# ============================================================
# 3. SHARED EPISODE RUNNER
# ============================================================

def run_episode(env, guard, seed=None):
    """
    Runs one episode with either guard implementation.

    The state-dependent guard observes env.alert_room before
    choosing the camera room.

    Returns:
        episode: training information
        outcome: environment outcome
        rounds: number of rounds played
    """

    env.reset(seed=seed)

    actions = []
    states = []

    total_return = 0.0
    rounds = 0

    is_state_dependent = isinstance(
        guard, StateDependentSoftmaxGuard
    )

    while True:

        if is_state_dependent:
            if not hasattr(env, "alert_room"):
                raise AttributeError(
                    "The environment must define env.alert_room "
                    "for the state-dependent guard."
                )

            alert_room = env.alert_room

            camera_room = guard.act(alert_room)
            states.append(alert_room)

        else:
            camera_room = guard.act()

        actions.append(camera_room)

        _, reward, terminated, truncated, info = env.step(
            camera_room
        )

        total_return += reward
        rounds += 1

        if (
            terminated
            or truncated
            or info.get("outcome") is not None
        ):
            break

    episode = {
        "actions": actions,
        "G": total_return
    }

    if is_state_dependent:
        episode["states"] = states

    return episode, info.get("outcome"), rounds


# ============================================================
# 4. SHARED TRAINING FUNCTION
# ============================================================

def train(
    env,
    guard,
    episodes=80_000,
    batch_size=32,
    seed=0
):
    """
    Trains either guard implementation.

    Returns:
        outcomes: outcome of each training episode
        returns: total return of each episode
    """

    rng = np.random.default_rng(seed)

    batch = []
    outcomes = []
    returns = []

    for ep in range(episodes):

        episode_seed = int(
            rng.integers(0, 2**31 - 1)
        )

        episode, outcome, rounds = run_episode(
            env,
            guard,
            seed=episode_seed
        )

        batch.append(episode)
        outcomes.append(outcome)
        returns.append(episode["G"])

        if len(batch) == batch_size:
            guard.update(batch)
            batch = []

    # Update using the remaining episodes.
    if batch:
        guard.update(batch)

    return outcomes, returns


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def evaluate(
    env,
    guard,
    episodes=5_000,
    seed=12345
):
    """
    Evaluates a trained guard without updating its parameters.

    Returns:
        catch_rate
        confidence_interval_half_width
        mean_rounds
    """

    rng = np.random.default_rng(seed)

    catches = []
    rounds_list = []

    for ep in range(episodes):

        episode_seed = int(
            rng.integers(0, 2**31 - 1)
        )

        episode, outcome, rounds = run_episode(
            env,
            guard,
            seed=episode_seed
        )

        # Positive return means the thief was caught.
        catches.append(episode["G"] > 0)
        rounds_list.append(rounds)

    catch_rate = float(np.mean(catches))

    ci = 1.96 * np.sqrt(
        catch_rate * (1.0 - catch_rate) / episodes
    )

    mean_rounds = float(np.mean(rounds_list))

    return catch_rate, ci, mean_rounds

# other utilities
def entropy(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum() / np.log(len(p)))   # 1 = uniform
