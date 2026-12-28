import numpy as np
from agent import SoftmaxGuard, train, evaluate
from env import MuseumHeistEnv
from museum import topologies

for name in ("open", "two_wings"):
    m = topologies()[name]
    for lr in (0.05, 0.2, 0.8, 3.2):
        scores = []
        for seed in (100, 101, 102):          # not the final seeds
            env = MuseumHeistEnv(m, beta=2.0)
            agent = SoftmaxGuard(m.n_rooms, tau=1.0, lr=lr, seed=seed)
            train(env, agent, 40_000, seed=seed)
            scores.append(evaluate(env, agent.probs(), seed=50_000)[0])
        print(name, lr, np.mean(scores).round(3), np.std(scores).round(3))