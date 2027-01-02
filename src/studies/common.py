import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import SoftmaxGuard, entropy, evaluate, train
from env import MuseumHeistEnv
from museum import topologies

def softmax(theta, tau):
    if tau <= 0:
        raise ValueError("temperature must be positive")
    z = theta / tau
    p = np.exp(z - z.max())
    return p / p.sum()


OUT = os.path.join(os.path.dirname(__file__), "..", "results")
TAUS = (0.5, 1.0, 2.0, 4.0)
BETAS = (0.0, 0.5, 2.0, 8.0)
TAU0, BETA0, LR, EVAL_EPISODES = 1.0, 2.0, 0.2, 5000
MAPS = topologies()


def cached(path, compute):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        return dict(np.load(path))
    result = compute()
    np.savez(path + ".tmp.npz", **result)
    os.replace(path + ".tmp.npz", path)          # never leaves a half-written run
    return result


def run(name, tau, beta, seed, episodes):
    """Train one guard and evaluate the frozen policy."""
    def compute():
        env = MuseumHeistEnv(MAPS[name], beta)
        agent = SoftmaxGuard(MAPS[name].n_rooms, tau, LR, seed=seed)
        split = episodes // 2
        _, first = train(env, agent, split, seed=seed)
        half = agent.probabilities()
        _, second = train(env, agent, episodes - split, seed=seed + 1000)
        p = agent.probabilities()
        rate = evaluate(env, agent, episodes=EVAL_EPISODES)[0]
        # evaluate consumes the agent RNG; retain its trained parameters.
        history = (np.asarray(first + second) > 0).astype(float)
        return dict(theta=agent.theta, p=p, history=history,
                    catch=rate, entropy=entropy(p),
                    drift=0.5 * np.abs(p - half).sum())
    return cached(f"{OUT}/runs/{name}_tau{tau}_beta{beta}_seed{seed}_ep{episodes}.npz", compute)


def posthoc(name, tau, seed, episodes):
    """Same theta (trained at tau=1), evaluated with another temperature."""
    def compute():
        p = softmax(run(name, TAU0, BETA0, seed, episodes)["theta"], tau)
        env = MuseumHeistEnv(MAPS[name], BETA0)
        agent = SoftmaxGuard(len(p), tau=tau, seed=seed)
        agent.theta = run(name, TAU0, BETA0, seed, episodes)["theta"].copy()
        return dict(p=p, catch=evaluate(env, agent, episodes=EVAL_EPISODES)[0], entropy=entropy(p))
    return cached(f"{OUT}/runs/posthoc_{name}_tau{tau}_seed{seed}_ep{episodes}.npz", compute)


def uniform_catch(name, beta):
    def compute():
        env = MuseumHeistEnv(MAPS[name], beta)
        p = np.full(MAPS[name].n_rooms, 1 / MAPS[name].n_rooms)
        agent = SoftmaxGuard(len(p), seed=12345)
        return dict(catch=evaluate(env, agent, episodes=EVAL_EPISODES)[0])
    return float(cached(f"{OUT}/runs/uniform_{name}_beta{beta}.npz", compute)["catch"])


def draw_map(ax, museum, p, numbers=True):
    im = ax.imshow(p.reshape(museum.height, museum.width), cmap="YlOrRd", vmin=0, vmax=1)
    if numbers:
        for s in range(museum.n_rooms):
            r, c = museum.cell(s)
            ax.text(c, r, f"{100 * p[s]:.0f}", ha="center", va="center", fontsize=7,
                    color="white" if p[s] > .6 else "black")
    for wall in museum.walls:
        a, b = sorted(wall)
        (r1, c1), (r2, c2) = museum.cell(a), museum.cell(b)
        if r1 == r2:
            ax.plot([c1 + .5] * 2, [r1 - .5, r1 + .5], "k", lw=3)
        else:
            ax.plot([c1 - .5, c1 + .5], [r1 + .5] * 2, "k", lw=3)
    ax.set_xticks([]); ax.set_yticks([])
    return im


def heatmap_grid(rows, row_labels, filename, title):
    """rows[i][j] = probability vector for row i and topology j (colour 0..1,
    numbers in %)."""
    fig, axes = plt.subplots(len(rows), len(MAPS), squeeze=False, layout="constrained",
                             figsize=(3 * len(MAPS), 3 * len(rows) + .5))
    for i, row in enumerate(rows):
        for j, (name, p) in enumerate(zip(MAPS, row)):
            im = draw_map(axes[i, j], MAPS[name], p)
            if i == 0:
                axes[i, j].set_title(name)
        axes[i, 0].set_ylabel(row_labels[i])
    fig.suptitle(title)
    fig.colorbar(im, ax=axes, shrink=.6, label="camera probability")
    fig.savefig(f"{OUT}/{filename}", dpi=130)
    plt.close(fig)


def curves(table, study, values, xlabel, filename):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, metric in zip(axes, ("catch", "entropy")):
        for name in MAPS:
            data = np.array([[r[metric] for r in table if r["study"] == study
                              and r["map"] == name and r["value"] == v] for v in values])
            ax.errorbar(range(len(values)), data.mean(1), data.std(1), marker="o",
                        capsize=3, label=name)
        ax.set_xticks(range(len(values)), [str(v) for v in values])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("catch rate" if metric == "catch" else "normalised entropy")
    axes[0].legend()
    fig.savefig(f"{OUT}/{filename}", dpi=130)
    plt.close(fig)


