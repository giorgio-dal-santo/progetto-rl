import numpy as np


def softmax(theta, tau):
    z = theta / tau
    p = np.exp(z - z.max())
    return p / p.sum()


class SoftmaxGuard:
    def __init__(self, n_actions, tau=1.0, lr=0.2, seed=0):
        self.theta = np.zeros(n_actions)         # uniform initial policy
        self.tau, self.lr = tau, lr
        self.baseline = 0.0
        self.rng = np.random.default_rng(seed)

    def probs(self):
        return softmax(self.theta, self.tau)

    def act(self, p=None):
        cdf = np.cumsum(self.probs() if p is None else p)
        return int(min(np.searchsorted(cdf, self.rng.random() * cdf[-1], "right"),
                       len(cdf) - 1))

    def update(self, batch):
        """batch: list of (actions, return).
        grad log pi(a) = (onehot(a) - pi) / tau
        grad J ~ mean_episodes[(G - b) * sum_t grad log pi(a_t)]"""
        p = self.probs()
        grad = np.zeros_like(self.theta)
        for actions, G in batch:
            counts = np.bincount(actions, minlength=len(p))
            grad += (G - self.baseline) * (counts - len(actions) * p) / self.tau
        self.theta += self.lr * grad / len(batch)
        # Baseline updated AFTER the gradient, so it is independent of this batch.
        self.baseline += 0.05 * (np.mean([G for _, G in batch]) - self.baseline)


class StateDependentSoftmaxGuard:
    """
    State-dependent guard policy.

    State 0: no alert
    State r+1: theft detected in room r
    """

    def __init__(self, n_rooms, tau=1.0, lr=0.2, seed=None):
        self.n_rooms = n_rooms
        self.n_states = n_rooms + 1
        self.tau = tau
        self.lr = lr
        self.rng = np.random.default_rng(seed)

        self.theta = np.zeros((self.n_states, n_rooms))
        self.baseline = 0.0
        self.baseline_lr = 0.05

    def state_index(self, alert_room):
        return 0 if alert_room is None else int(alert_room) + 1

    def probabilities(self, alert_room):
        s = self.state_index(alert_room)

        logits = self.theta[s] / self.tau
        logits -= np.max(logits)

        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum()

    def act(self, alert_room):
        p = self.probabilities(alert_room)
        return int(self.rng.choice(self.n_rooms, p=p))

    def update(self, batch):
        grad = np.zeros_like(self.theta)

        for episode in batch:
            states = episode["states"]
            actions = episode["actions"]
            G = episode["G"]

            advantage = G - self.baseline

            for alert_room in set(states):
                s = self.state_index(alert_room)

                state_actions = [
                    a for st, a in zip(states, actions)
                    if st == alert_room
                ]

                counts = np.bincount(
                    state_actions,
                    minlength=self.n_rooms
                )

                n = len(state_actions)
                p = self.probabilities(alert_room)

                grad[s] += (
                    advantage * (counts - n * p) / self.tau
                )

        if batch:
            grad /= len(batch)
            self.theta += self.lr * grad

            mean_return = np.mean([ep["G"] for ep in batch])
            self.baseline += self.baseline_lr * (
                mean_return - self.baseline
            )


def run_episode(env, agent, p, seed=None):
    """Play until the outcome is decided. Camera choices made after the escape
    cannot change the reward, so they are not simulated or learned from."""
    env.reset(seed=seed)
    actions = []
    while True:
        a = agent.act(p)
        _, reward, terminated, truncated, info = env.step(a)
        actions.append(a)
        if info["outcome"] is not None or terminated or truncated:
            return actions, reward


def train(env, agent, episodes=40_000, batch_size=32, seed=0):
    env.reset(seed=seed)
    history = []
    for _ in range(episodes // batch_size):
        p = agent.probs()
        batch = [run_episode(env, agent, p) for _ in range(batch_size)]
        agent.update(batch)
        history.append(np.mean([G > 0 for _, G in batch]))
    return np.array(history)


def evaluate(env, p, episodes=5000, seed=12345):
    """Frozen policy, fresh episodes. Returns catch rate, 95% CI half-width,
    and mean rounds until the outcome. Same seed => same start/target pairs."""
    agent = SoftmaxGuard(len(p), seed=seed)
    wins, lengths = 0, 0
    for i in range(episodes):
        actions, G = run_episode(env, agent, p, seed=seed + i)
        wins += G > 0
        lengths += len(actions)
    rate = wins / episodes
    return rate, 1.96 * np.sqrt(rate * (1 - rate) / episodes), lengths / episodes


def entropy(p):
    q = p[p > 0]
    return float(-(q * np.log(q)).sum() / np.log(len(p)))   # 1 = uniform
