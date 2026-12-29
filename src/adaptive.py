"""Variant 1: the thief learns its prudence beta while the guard learns theta.

Thief policy (Gaussian, over its parameter): at the start of each heist
    z ~ N(mu, SIGMA^2),   beta = exp(z)
and the heist is played with that beta. Thief return = -G. REINFORCE:
    grad_mu = (-G - b) * (z - mu) / SIGMA^2
Shortest path itself is not differentiable; sampling beta avoids needing that.

Usage: python adaptive.py     (cached in results/adaptive_runs, resumable)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import SoftmaxGuard, evaluate, run_episode, train
from env import MuseumHeistEnv
from museum import topologies

SIGMA, THIEF_LR, GUARD_LR, BATCH = 0.7, 0.05, 0.2, 32
EPISODES, SEEDS, INITS = 80_000, range(5), (0.1, 2.0)
GRID = (0.0, 0.1, 0.5, 2.0, 8.0, 32.0) # fixed betas used for testing
Z_MIN, Z_MAX = np.log(0.01), np.log(50.0)
OUT = "results"
MAPS = topologies()


class BetaLearner:
    def __init__(self, beta0, lr=THIEF_LR, sigma=SIGMA, seed=0):
        self.mu, self.lr, self.sigma = np.log(beta0), lr, sigma
        self.baseline = 0.0
        self.rng = np.random.default_rng(seed + 777)

    @property
    def beta(self):
        return float(np.exp(self.mu))

    def sample(self):
        z = self.rng.normal(self.mu, self.sigma)
        return z, float(np.exp(np.clip(z, Z_MIN, Z_MAX)))

    def update(self, zs, returns):
        zs, returns = np.asarray(zs), np.asarray(returns)
        grad = np.mean((returns - self.baseline) * (zs - self.mu)) / self.sigma ** 2
        self.mu = float(np.clip(self.mu + self.lr * grad, Z_MIN, Z_MAX))
        self.baseline += 0.05 * (returns.mean() - self.baseline)


def cotrain(museum, beta0, seed, episodes=EPISODES): # trains both agents simultaneously
    env = MuseumHeistEnv(museum)
    env.reset(seed=seed)
    guard = SoftmaxGuard(museum.n_rooms, lr=GUARD_LR, seed=seed)
    thief = BetaLearner(beta0, seed=seed)
    
    betas, catches = [], []
    for _ in range(episodes // BATCH):
        p = guard.probs()
        
        batch, zs = [], []
        for _ in range(BATCH):
            z, env.thief.beta = thief.sample()
            batch.append(run_episode(env, guard, p))
            zs.append(z)
        
        returns = [G for _, G in batch]
        betas.append(thief.beta)
        catches.append(np.mean([G > 0 for G in returns]))
        
        guard.update(batch)
        thief.update(zs, [-G for G in returns])
        
    return dict(p=guard.probs(), beta=thief.beta,
                betas=np.array(betas), catches=np.array(catches))


def against(museum, p, beta):
    return evaluate(MuseumHeistEnv(museum, beta), p, 5000)[0]


def run(name, beta0, seed):
    path = f"{OUT}/adaptive_runs/{name}_init{beta0}_seed{seed}"
    if os.path.exists(path + ".npz"):
        return dict(np.load(path + ".npz"))
    
    r = cotrain(MAPS[name], beta0, seed) # Co-train
    r["grid"] = np.array([against(MAPS[name], r["p"], b) for b in GRID]) # Evaluates the learned guard against all fixed beta values
    r["at_learned"] = against(MAPS[name], r["p"], r["beta"]) # Evaluates the learned guard against the learned thief
    
    np.savez(path + ".tmp.npz", **r)
    os.replace(path + ".tmp.npz", path + ".npz")
    return r


def fixed_guard(name, seed): # trains a reference guard against a thief with a fixed prudence (beta=2) - baseline for comparison
    path = f"{OUT}/adaptive_runs/{name}_fixed_seed{seed}"
    if os.path.exists(path + ".npz"):
        return dict(np.load(path + ".npz"))
    
    env = MuseumHeistEnv(MAPS[name], 2.0)
    guard = SoftmaxGuard(MAPS[name].n_rooms, lr=GUARD_LR, seed=seed)
    
    train(env, guard, EPISODES, seed=seed)
    grid = np.array([against(MAPS[name], guard.probs(), b) for b in GRID])
    
    np.savez(path + ".tmp.npz", p=guard.probs(), grid=grid)
    os.replace(path + ".tmp.npz", path + ".npz")
    return dict(p=guard.probs(), grid=grid)


def main():
    os.makedirs(f"{OUT}/adaptive_runs", exist_ok=True)
    fig, axes = plt.subplots(2, len(MAPS), figsize=(14, 6), layout="constrained")
    
    for j, name in enumerate(MAPS):
        print(f"\n== {name} ==", flush=True)
        
        for beta0 in INITS:
            runs = [run(name, beta0, s) for s in SEEDS]
            betas = [float(r["beta"]) for r in runs]
            c = np.array([r["at_learned"] for r in runs])
            grid = np.mean([r["grid"] for r in runs], axis=0)
            
            print(f"init beta {beta0}: learned beta per seed {np.round(betas, 2)} | "
                  f"catch {c.mean():.3f}+-{c.std():.3f}")
            print("   co-trained guard vs fixed beta " +
                  "  ".join(f"{b}:{v:.3f}" for b, v in zip(GRID, grid)), flush=True)
            
            curve = np.mean([r["betas"] for r in runs], axis=0)
            axes[0, j].plot(np.arange(len(curve)) * BATCH, curve, label=f"init {beta0}")
            rate = np.mean([r["catches"] for r in runs], axis=0)
            axes[1, j].plot(np.arange(len(rate) - 99) * BATCH,
                            np.convolve(rate, np.ones(100) / 100, "valid"))
            
        ref = np.mean([fixed_guard(name, s)["grid"] for s in SEEDS], axis=0)
        print("   beta=2 guard     vs fixed beta " +
              "  ".join(f"{b}:{v:.3f}" for b, v in zip(GRID, ref)), flush=True)
        axes[0, j].set_title(name)
        axes[0, j].set_yscale("log")
        axes[1, j].set_xlabel("episodes")
        
    axes[0, 0].set_ylabel("beta = exp(mu)")
    axes[1, 0].set_ylabel("catch rate")
    axes[0, 0].legend()
    fig.savefig(f"{OUT}/4_adaptive_thief.png", dpi=130)


if __name__ == "__main__":
    main()
    