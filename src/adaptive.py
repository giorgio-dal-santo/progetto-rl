"""Variant 1: the thief learns its prudence beta while the guard learns theta.

Thief policy (Gaussian, over its parameter): at the start of each heist
    z ~ N(mu, SIGMA^2),   beta = exp(z)
and the heist is played with that beta. Thief return = -G. REINFORCE:
    grad_mu = (-G - b) * (z - mu) / SIGMA^2
Shortest path itself is not differentiable; sampling beta avoids needing that.

Usage: python adaptive.py     (cached in results/adaptive_runs, resumable)
"""
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import SoftmaxGuard, evaluate, run_episode, train
from env import MuseumHeistEnv
from museum import topologies
from thief import Thief

SIGMA, THIEF_LR, GUARD_LR, BATCH = 0.7, 0.05, 0.2, 32
EPISODES, SEEDS, INITS = 80_000, range(5), (0.1, 2.0)
GRID = (0.0, 0.1, 0.5, 2.0, 8.0, 32.0) # fixed betas used for testing
Z_MIN, Z_MAX = np.log(0.01), np.log(50.0)
OUT = Path("results_v2")
MAPS = topologies()

# Experiment 2 settings. Each scenario is shared across every beta value.
PATH_BETAS = (0.0, 0.1, 0.5, 2.0, 8.0, 32.0)
PATH_SCENARIOS = 300
HISTORY_ROUNDS = 20


class BetaLearner:
    def __init__(self, beta0, lr=THIEF_LR, sigma=SIGMA, seed=0):
        self.mu, self.lr, self.sigma = np.log(beta0), lr, sigma
        self.baseline = 0.0
        self.rng = np.random.default_rng(seed + 777)

    @property
    def beta(self):
        return float(np.exp(self.mu))

    def sample(self):
        z = self.rng.normal(self.mu, self.sigma) # z ~ N(mu, SIGMA^2)
        return z, float(np.exp(z)) # beta = exp(z)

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

# ---------------------------------------------------------------------------
# Experiment 2: fixed-scenario shortest-path sensitivity to beta
# ---------------------------------------------------------------------------

def _make_surveillance_history(n_rooms, rng, rounds=HISTORY_ROUNDS):
    """Generate one plausible prior camera history, shared by all betas."""
    last_seen = np.full(n_rooms, -np.inf)
    for t in range(1, rounds + 1):
        last_seen[int(rng.integers(n_rooms))] = t
    return last_seen, rounds + 1


def deterministic_shortest_path(museum, start, target, last_seen, t, beta):
    """Reconstruct a cheapest path using Thief's actual cost/distance methods.

    Deterministic room-id tie-breaking removes random tie-break noise, so any
    measured difference is attributable to beta and the scenario, not RNG.
    """
    thief = Thief(museum, beta)
    costs = thief.room_costs(last_seen, t).tolist()
    distances = thief.distances_to(target, costs)
    path = [int(start)]
    current = int(start)
    visited = {current}

    while current != target:
        options = museum.neighbors[current]
        if not options:
            raise RuntimeError(f"room {current} has no exits")
        totals = [(costs[v] + distances[v], v) for v in options]
        best = min(value for value, _ in totals)
        # Match next_room's tolerance, but resolve ties deterministically.
        tied = [v for value, v in totals if value <= best + 1e-9]
        nxt = min(tied)
        if nxt in visited:
            raise RuntimeError("shortest-path reconstruction encountered a cycle")
        path.append(nxt)
        visited.add(nxt)
        current = nxt
    return tuple(path)


def experiment_paths(maps=None, betas=PATH_BETAS, scenarios=PATH_SCENARIOS,
                     seed=20261229, out_dir=OUT):
    """Compare complete paths under paired fixed start/target/history scenarios."""
    maps = MAPS if maps is None else maps
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    summary = {}

    for name, museum in maps.items():
        rng = np.random.default_rng(seed + sum(map(ord, name)))
        paths_by_beta = {float(b): [] for b in betas}
        for _ in range(scenarios):
            start, target = rng.choice(museum.n_rooms, size=2, replace=False)
            last_seen, t = _make_surveillance_history(museum.n_rooms, rng)
            for beta in betas:
                path = deterministic_shortest_path(
                    museum, int(start), int(target), last_seen, t, float(beta))
                paths_by_beta[float(beta)].append(path)

        reference = paths_by_beta[float(betas[0])]
        changed = {}
        for beta in betas:
            beta = float(beta)
            paths = paths_by_beta[beta]
            changed[beta] = float(np.mean([p != q for p, q in zip(paths, reference)]))
            for i, path in enumerate(paths):
                rows.append({
                    "topology": name, "scenario": i, "beta": beta,
                    "start": path[0], "target": path[-1],
                    "path_length_edges": len(path) - 1,
                    "path": "-".join(map(str, path)),
                    "differs_from_beta_0": int(path != reference[i]),
                })
        summary[name] = changed

    csv_path = out_dir / "experiment2_paths.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, len(maps), figsize=(4 * len(maps), 3.5),
                             squeeze=False, layout="constrained")
    for ax, (name, changed) in zip(axes[0], summary.items()):
        xs = list(map(float, betas))
        ax.plot(xs, [changed[x] for x in xs], marker="o")
        ax.set_xscale("symlog", linthresh=0.1)
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(name)
        ax.set_xlabel("beta")
        ax.grid(alpha=0.25)
    axes[0, 0].set_ylabel("fraction of paths changed vs beta=0")
    fig.savefig(out_dir / "experiment2_path_sensitivity.png", dpi=160)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Experiment 3: learned guard probabilities on the actual room grid
# ---------------------------------------------------------------------------

def _draw_door_walls(ax, museum):
    """Draw closed doors as thick grid-line segments; rooms themselves stay open."""
    for edge in museum.walls:
        a, b = tuple(edge)
        ra, ca = museum.cell(a)
        rb, cb = museum.cell(b)
        if ra == rb:  # horizontal neighbours: wall lies on a vertical grid line
            x = max(ca, cb)
            y = ra
            ax.plot([x, x], [y, y + 1], color="black", linewidth=3.0)
        else:         # vertical neighbours: wall lies on a horizontal grid line
            x = ca
            y = max(ra, rb)
            ax.plot([x, x + 1], [y, y], color="black", linewidth=3.0)


def experiment_guard_heatmaps(out_dir=OUT):
    out_dir = Path(out_dir)
    heat_dir = out_dir / "guard_heatmaps"
    heat_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "experiment3_guard_probabilities.csv"
    csv_rows = []

    for name, museum in MAPS.items():
        conditions = [
            ("adaptive_init_0.1", [run(name, 0.1, s)["p"] for s in SEEDS]),
            ("adaptive_init_2.0", [run(name, 2.0, s)["p"] for s in SEEDS]),
            ("fixed_beta_2.0", [fixed_guard(name, s)["p"] for s in SEEDS]),
        ]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout="constrained")
        for ax, (label, policies) in zip(axes, conditions):
            arr = np.asarray(policies, dtype=float)
            mean = arr.mean(axis=0).reshape(museum.height, museum.width)
            std = arr.std(axis=0).reshape(museum.height, museum.width)
            im = ax.imshow(mean, vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_title(label.replace("_", " "))
            ax.set_xticks(range(museum.width))
            ax.set_yticks(range(museum.height))
            ax.set_xticks(np.arange(-0.5, museum.width, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, museum.height, 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=0.7, alpha=0.8)
            ax.tick_params(which="minor", bottom=False, left=False)
            _draw_door_walls(ax, museum)
            for r in range(museum.height):
                for c in range(museum.width):
                    room = museum.room(r, c)
                    ax.text(c, r, f"{mean[r,c]:.2f}",
                            ha="center", va="center", color="white", fontsize=8)
                    csv_rows.append({
                        "topology": name, "condition": label, "room": room,
                        "row": r, "col": c, "mean_probability": mean[r, c],
                        "std_across_seeds": std[r, c],
                    })
            ax.set_xlim(-0.5, museum.width - 0.5)
            ax.set_ylim(museum.height - 0.5, -0.5)
        fig.colorbar(im, ax=axes, label="guard camera-selection probability",
                     shrink=0.82)
        fig.suptitle(f"{name}: learned guard policies (mean over {len(SEEDS)} seeds)")
        fig.savefig(heat_dir / f"{name}_guard_probabilities.png", dpi=170)
        plt.close(fig)

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)


def main():
    (OUT / "adaptive_runs").mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, len(MAPS), figsize=(14, 6), layout="constrained")

    for j, name in enumerate(MAPS):
        print(f"\n== {name} ==", flush=True)
        for beta0 in INITS:
            runs = [run(name, beta0, s) for s in SEEDS]
            learned = [float(r["beta"]) for r in runs]
            catch = np.asarray([r["at_learned"] for r in runs])
            grid = np.mean([r["grid"] for r in runs], axis=0)
            print(f"init beta {beta0}: learned median beta per seed "
                  f"{np.round(learned, 2)} | catch {catch.mean():.3f}+-{catch.std():.3f}")
            print("   co-trained guard vs fixed beta " +
                  "  ".join(f"{b}:{v:.3f}" for b, v in zip(GRID, grid)), flush=True)

            curve = np.mean([r["betas"] for r in runs], axis=0)
            axes[0, j].plot(np.arange(1, len(curve) + 1) * BATCH, curve,
                            label=f"init {beta0}")
            rate = np.mean([r["catches"] for r in runs], axis=0)
            if len(rate) >= 100:
                smooth = np.convolve(rate, np.ones(100) / 100, "valid")
                axes[1, j].plot(np.arange(100, len(rate) + 1) * BATCH, smooth)

        ref_runs = [fixed_guard(name, s) for s in SEEDS]
        ref = np.mean([r["grid"] for r in ref_runs], axis=0)
        print("   beta=2 guard     vs fixed beta " +
              "  ".join(f"{b}:{v:.3f}" for b, v in zip(GRID, ref)), flush=True)
        axes[0, j].set_title(name)
        axes[0, j].set_yscale("log")
        axes[0, j].set_xlabel("episodes")
        axes[1, j].set_xlabel("episodes")

    axes[0, 0].set_ylabel("median beta = exp(mu)")
    axes[1, 0].set_ylabel("catch rate (100-batch moving average)")
    axes[0, 0].legend()
    fig.savefig(OUT / "4_adaptive_thief.png", dpi=150)
    plt.close(fig)

    print("\n== Experiment 2: path sensitivity ==", flush=True)
    path_summary = experiment_paths()
    for name, values in path_summary.items():
        print(name + ": " + "  ".join(
            f"beta={b:g}: {v:.1%} changed" for b, v in values.items()), flush=True)

    print("\n== Experiment 3: guard heatmaps ==", flush=True)
    experiment_guard_heatmaps()
    print(f"Saved experiments under {OUT.resolve()}", flush=True)


if __name__ == "__main__":
    main()
