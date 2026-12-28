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
