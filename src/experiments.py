"""Three studies, each with several training seeds:
  1. museum topology                (tau=1, beta=2)
  2. policy temperature x topology  (beta=2)
  3. thief's prudence x topology    (tau=1)

Usage: python experiments.py [--seeds 5] [--episodes 40000]
Every trained run is cached in results/runs, so an interrupted execution
resumes where it stopped. Delete that folder after changing env/thief/agent.
"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agent import SoftmaxGuard, entropy, evaluate, softmax, train
from env import MuseumHeistEnv
from museum import topologies

OUT = "results"
TAUS = (0.5, 1.0, 2.0, 4.0)
BETAS = (0.0, 0.5, 2.0, 8.0)
TAU0, BETA0, LR, EVAL_EPISODES = 1.0, 2.0, 0.2, 5000
MAPS = topologies()


def cached(path, compute):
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
        first = train(env, agent, episodes // 2, seed=seed)
        half = agent.probs()
        second = train(env, agent, episodes // 2, seed=seed + 1000)
        p = agent.probs()
        return dict(theta=agent.theta, p=p, history=np.concatenate([first, second]),
                    catch=evaluate(env, p, EVAL_EPISODES)[0], entropy=entropy(p),
                    # total variation distance between half-way and final policy
                    drift=0.5 * np.abs(p - half).sum())
    return cached(f"{OUT}/runs/{name}_tau{tau}_beta{beta}_seed{seed}_ep{episodes}.npz", compute)


def posthoc(name, tau, seed, episodes):
    """Same theta (trained at tau=1), evaluated with another temperature."""
    def compute():
        p = softmax(run(name, TAU0, BETA0, seed, episodes)["theta"], tau)
        env = MuseumHeistEnv(MAPS[name], BETA0)
        return dict(p=p, catch=evaluate(env, p, EVAL_EPISODES)[0], entropy=entropy(p))
    return cached(f"{OUT}/runs/posthoc_{name}_tau{tau}_seed{seed}_ep{episodes}.npz", compute)


def uniform_catch(name, beta):
    def compute():
        env = MuseumHeistEnv(MAPS[name], beta)
        p = np.full(MAPS[name].n_rooms, 1 / MAPS[name].n_rooms)
        return dict(catch=evaluate(env, p, EVAL_EPISODES)[0])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=40_000)
    args = parser.parse_args()
    seeds, ep = range(args.seeds), args.episodes
    os.makedirs(f"{OUT}/runs", exist_ok=True)
    table = []

    def study(label, title, values, one_run, baseline):
        print(f"\n== {title} ==")
        print(f"{'map':10s} {'value':>6s} {'catch':>15s} {'uniform':>8s} {'entropy':>13s} {'drift':>6s}")
        rows = [[] for _ in values]
        for name in MAPS:
            for i, v in enumerate(values):
                runs = [one_run(name, v, s) for s in seeds]
                rows[i].append(np.mean([r["p"] for r in runs], axis=0))
                for s, r in zip(seeds, runs):
                    table.append(dict(study=label, map=name, value=v, seed=s,
                                      catch=float(r["catch"]), entropy=float(r["entropy"]),
                                      drift=float(r["drift"]) if "drift" in r else ""))
                c = np.array([r["catch"] for r in runs])
                h = np.array([r["entropy"] for r in runs])
                drift = f"{np.mean([r['drift'] for r in runs]):6.3f}" if "drift" in runs[0] else "     -"
                print(f"{name:10s} {v:>6} {c.mean():7.3f}+-{c.std():.3f} {baseline(name, v):8.3f} "
                      f"{h.mean():6.3f}+-{h.std():.3f} {drift}", flush=True)
        return rows

    # 1. topology
    rows = study("topology", "1. Topology (tau=1, beta=2)", (BETA0,),
                 lambda n, v, s: run(n, TAU0, v, s, ep), uniform_catch)
    heatmap_grid(rows, ["seed mean"], "1_topology.png", "Topology (tau=1, beta=2)")
    per_seed = [[run(n, TAU0, BETA0, s, ep)["p"] for n in MAPS] for s in seeds]
    heatmap_grid(per_seed, [f"seed {s}" for s in seeds], "1_topology_per_seed.png",
                 "Individual training seeds")
    plt.figure(figsize=(7, 4))
    for name in MAPS:
        h = np.mean([run(name, TAU0, BETA0, s, ep)["history"] for s in seeds], axis=0)
        k = min(50, len(h))
        plt.plot(np.arange(len(h) - k + 1) * 32, np.convolve(h, np.ones(k) / k, "valid"), label=name)
    plt.xlabel("episodes"); plt.ylabel("training catch rate"); plt.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/1_learning_curves.png", dpi=130); plt.close()

    # 2. temperature x topology
    for label, title, fn, stem in (
            ("tau_train", "2a. Temperature during training (fixed lr)",
             lambda n, v, s: run(n, v, BETA0, s, ep), "2a_tau_train"),
            ("tau_after", "2b. Temperature changed after training at tau=1",
             lambda n, v, s: posthoc(n, v, s, ep), "2b_tau_after")):
        rows = study(label, title, TAUS, fn, lambda n, v: uniform_catch(n, BETA0))
        heatmap_grid(rows, [f"tau={t}" for t in TAUS], f"{stem}_heatmaps.png", title)
        curves(table, label, TAUS, "tau", f"{stem}_curves.png")

    # 3. prudence x topology
    rows = study("beta", "3. Prudence (tau=1)", BETAS,
                 lambda n, v, s: run(n, TAU0, v, s, ep), uniform_catch)
    heatmap_grid(rows, [f"beta={b}" for b in BETAS], "3_beta_heatmaps.png", "Prudence vs topology")
    curves(table, "beta", BETAS, "beta", "3_beta_curves.png")

    with open(f"{OUT}/all_runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
