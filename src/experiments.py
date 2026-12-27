import csv
from itertools import product
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from agent import SurveillanceAgent
from baselines import UniformSurveillance
from environment import MuseumEnvironment
from thief import Thief
from training import evaluate_agent, train_agent


def create_open_museum(rows=3, cols=3):
    return MuseumEnvironment(rows=rows, cols=cols)

# only for 3x3 museum
def create_walled_museum(rows=3, cols=3):
    museum = MuseumEnvironment(rows=rows, cols=cols)
    for edge in ((1, 4), (4, 7), (3, 4)):
        museum.add_wall(*edge)
    return museum

# only for 3x3 museum
def create_bottleneck_museum(rows=3, cols=3):
    museum = MuseumEnvironment(rows=rows, cols=cols)
    # Keep a connected, narrow route through the center of the grid.
    allowed_edges = {
        (0, 1), (1, 2), (1, 4), (3, 4),
        (4, 5), (4, 7), (6, 7), (7, 8),
    }
    for u, v in list(museum.graph.edges):
        if (u, v) not in allowed_edges and (v, u) not in allowed_edges:
            museum.add_wall(u, v)
    return museum

def default_topologies():
    """Return fresh environments so experiment conditions never share state."""
    return {
        "open": create_open_museum,
        "walled": create_walled_museum,
        "bottleneck": create_bottleneck_museum,
    }


def run_factorial_experiment(
    topologies=None,
    temperatures=(0.2, 0.5, 1.0, 2.0, 5.0),
    prudence_values=(0.0, 0.5, 1.0, 2.0, 5.0),
    seeds=(0,),
    training_batches=1000,
    batch_size=20,
    evaluation_episodes=500,
    learning_rate=0.01,
    max_steps=200,
    include_uniform_baseline=True,
    verbose=True,
):
    """Train/evaluate each topology × temperature × prudence × seed condition.

    ``topologies`` maps readable names to zero-argument environment factories.
    Results are keyed by ``(topology, temperature, beta)`` and include metrics,
    final policy probabilities, and per-seed observations.
    """
    topologies = default_topologies() if topologies is None else topologies
    temperatures = tuple(float(value) for value in temperatures)
    prudence_values = tuple(float(value) for value in prudence_values)
    seeds = tuple(int(seed) for seed in seeds)

    if not topologies or not temperatures or not prudence_values or not seeds:
        raise ValueError("Topologies, temperatures, prudence values, and seeds must be non-empty")
    if any(tau <= 0 for tau in temperatures):
        raise ValueError("Every temperature must be positive")
    if any(beta < 0 for beta in prudence_values):
        raise ValueError("Prudence values must be non-negative")
    if training_batches <= 0 or batch_size <= 0 or evaluation_episodes <= 0:
        raise ValueError("Episode counts must be positive")

    results = {}
    conditions = product(topologies.items(), temperatures, prudence_values)
    for (topology_name, museum_factory), tau, beta in conditions:
        condition_key = (topology_name, tau, beta)
        seed_runs = []

        if verbose:
            print(f"\n=== topology={topology_name}, temperature={tau:g}, prudence={beta:g} ===")

        for seed in seeds:
            # The environment and all stochastic choices use NumPy's global RNG.
            # Reset per seed to make each condition reproducible.
            np.random.seed(seed)
            museum = museum_factory()
            rooms = list(museum.graph.nodes)
            thief = Thief(museum, beta=beta)
            agent = SurveillanceAgent(rooms, temperature=tau)

            train_agent(
                museum,
                thief,
                agent,
                episodes=training_batches,
                batch_size=batch_size,
                learning_rate=learning_rate,
            )
            np.random.seed(seed + 1_000_000)
            learned_metrics = evaluate_agent(
                museum,
                thief,
                agent,
                episodes=evaluation_episodes,
                max_steps=max_steps,
                verbose=False,
            )

            run = {
                "seed": seed,
                "metrics": learned_metrics,
                "probabilities": dict(zip(rooms, agent.get_probabilities().tolist())),
            }
            if include_uniform_baseline:
                np.random.seed(seed + 1_000_000)
                run["uniform_metrics"] = evaluate_agent(
                    museum,
                    thief,
                    UniformSurveillance(rooms),
                    episodes=evaluation_episodes,
                    max_steps=max_steps,
                    verbose=False,
                )
            seed_runs.append(run)

        metric_names = seed_runs[0]["metrics"].keys()
        mean_metrics = {}
        std_metrics = {}

        for name in metric_names:

            values = [
                run["metrics"][name]
                for run in seed_runs
            ]

            mean_metrics[name] = float(np.mean(values))

            std_metrics[name] = float(
                np.std(values, ddof=1)
            ) if len(values) > 1 else 0.0
            
        mean_probabilities = {
            room: float(np.mean([run["probabilities"][room] for run in seed_runs]))
            for room in seed_runs[0]["probabilities"]
        }
        summary = {
            "metrics": mean_metrics,
            "std_metrics": std_metrics,
            "probabilities": mean_probabilities,
            "runs": seed_runs
        }
        if include_uniform_baseline:
            baseline_names = seed_runs[0]["uniform_metrics"].keys()
            summary["uniform_metrics"] = {
                name: float(np.mean([run["uniform_metrics"][name] for run in seed_runs]))
                for name in baseline_names
            }
        results[condition_key] = summary

        if verbose:
            metrics = summary["metrics"]
            print(
                f"catch={metrics['catch_rate']:.1%}, escape={metrics['escape_rate']:.1%}, "
                f"timeout={metrics['timeout_rate']:.1%}, steps={metrics['average_steps']:.1f}"
            )

    return results


def print_factorial_summary(results):
    """Print one compact row per experimental condition."""
    print("\nFactorial experiment summary")
    print("topology       tau   beta   catch   escape   timeout   uniform catch")
    for (topology, tau, beta), result in results.items():
        metrics = result["metrics"]
        baseline = result.get("uniform_metrics", {}).get("catch_rate", float("nan"))
        print(
            f"{topology:<13} {tau:>4.1f}  {beta:>5.1f}  "
            f"{metrics['catch_rate']:>6.1%}  {metrics['escape_rate']:>6.1%}  "
            f"{metrics['timeout_rate']:>7.1%}  {baseline:>12.1%}"
        )


def _train_and_evaluate_setting(
    museum_factory,
    temperature,
    beta,
    training_batches,
    batch_size,
    learning_rate,
    seeds,
    evaluation_episodes,
    max_steps,
):
    runs = []
    for seed in seeds:
        np.random.seed(seed)
        museum = museum_factory()
        rooms = list(museum.graph.nodes)
        agent = SurveillanceAgent(rooms, temperature=temperature)
        thief = Thief(museum, beta=beta)
        train_agent(
            museum,
            thief,
            agent,
            episodes=training_batches,
            batch_size=batch_size,
            learning_rate=learning_rate,
        )
        np.random.seed(seed + 1_000_000)
        metrics = evaluate_agent(
            museum,
            thief,
            agent,
            episodes=evaluation_episodes,
            max_steps=max_steps,
            verbose=False,
        )
        runs.append({"seed": seed, "metrics": metrics,
                     "probabilities": dict(zip(rooms, agent.get_probabilities().tolist()))})

    metrics = runs[0]["metrics"].keys()
    summary = {
        name: float(np.mean([run["metrics"][name] for run in runs]))
        for name in metrics
    }
    summary["catch_rate_std"] = float(
        np.std([run["metrics"]["catch_rate"] for run in runs])
    )
    summary["runs"] = runs
    return summary


def run_training_stability_experiment(
    training_batches=(500, 1000, 2000, 5000),
    learning_rates=(0.001, 0.005, 0.01, 0.05),
    seeds=range(5),
    temperature=1.0,
    beta=1.0,
    museum_factory=create_open_museum,
    batch_size=20,
    evaluation_episodes=500,
    max_steps=200,
    verbose=True,
):
    """Experiment A: evaluate duration and learning-rate stability."""
    results = {}
    seeds = tuple(seeds)
    for batches, rate in product(training_batches, learning_rates):
        key = (int(batches), float(rate))
        if verbose:
            print(f"\nStability: batches={key[0]}, learning_rate={key[1]:g}")
        result = _train_and_evaluate_setting(
            museum_factory, temperature, beta, key[0], batch_size, key[1],
            seeds, evaluation_episodes, max_steps,
        )
        results[key] = result
        if verbose:
            print(f"catch={result['catch_rate']:.1%} ± {result['catch_rate_std']:.1%}")
    return results


def select_stable_training_setting(results):
    """Select best mean catch rate, then lowest seed variation, then shortest run."""
    if not results:
        raise ValueError("Cannot select parameters from empty results")
    return max(
        results,
        key=lambda key: (
            results[key]["catch_rate"],
            -results[key]["catch_rate_std"],
            -key[0],
            -key[1],
        ),
    )


def run_batch_size_experiment(
    training_batches,
    learning_rate,
    batch_sizes=(10, 20, 50),
    seeds=range(5),
    temperature=1.0,
    beta=1.0,
    museum_factory=create_open_museum,
    evaluation_episodes=500,
    max_steps=200,
    verbose=True,
):
    """Experiment B: compare batch sizes at selected rate and duration."""
    results = {}
    seeds = tuple(seeds)
    for batch_size in batch_sizes:
        batch_size = int(batch_size)
        if verbose:
            print(f"\nBatch size: {batch_size}")
        result = _train_and_evaluate_setting(
            museum_factory, temperature, beta, int(training_batches), batch_size,
            float(learning_rate), seeds, evaluation_episodes, max_steps,
        )
        results[batch_size] = result
        if verbose:
            print(f"catch={result['catch_rate']:.1%} ± {result['catch_rate_std']:.1%}")
    return results


def select_batch_size(results):
    """Choose batch size by catch rate, stability, then computational cost."""
    if not results:
        raise ValueError("Cannot select a batch size from empty results")
    return max(
        results,
        key=lambda size: (
            results[size]["catch_rate"],
            -results[size]["catch_rate_std"],
            -size,
        ),
    )

def save_results_csv(results, filename):
    if not results:
        print("No results to save.")
        return

    rows = []
    for (topology, tau, beta), summary in results.items():
        metrics = summary.get("metrics", {})
        uniform_metrics = summary.get("uniform_metrics", {})
        rows.append({
            "topology": topology,
            "temperature": tau,
            "prudence": beta,
            "catch_rate": metrics.get("catch_rate"),
            "catch_rate_std": summary["std_metrics"]["catch_rate"],            
            "escape_rate": metrics.get("escape_rate"),
            "escape_rate_std": summary["std_metrics"]["escape_rate"],
            "timeout_rate": metrics.get("timeout_rate"),
            "timeout_rate_std": summary["std_metrics"]["timeout_rate"],
            "average_steps": metrics.get("average_steps"),
            "uniform_catch_rate": uniform_metrics.get("catch_rate"),
            "uniform_escape_rate": uniform_metrics.get("escape_rate"),
            "uniform_timeout_rate": uniform_metrics.get("timeout_rate"),
            "uniform_average_steps": uniform_metrics.get("average_steps"),
        })

    fieldnames = list(rows[0].keys())
    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Results saved to {filename}")
    
def plot_factorial_heatmaps(filename):

    df = pd.read_csv(filename)
    df.columns = df.columns.str.strip()

    topologies = df["topology"].unique()

    fig, axes = plt.subplots(
        1, len(topologies),
        figsize=(16, 5)
    )

    for ax, topology in zip(axes, topologies):

        subset = df[df["topology"] == topology]

        pivot = subset.pivot(
            index="prudence",
            columns="temperature",
            values="catch_rate"
        )

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            vmin=0,
            vmax=1,
            ax=ax
        )

        ax.set_title(topology.capitalize())
        ax.set_xlabel("Temperature")
        ax.set_ylabel("Thief prudence")

    plt.suptitle("Catch Rate: Temperature × Prudence × Topology")
    plt.tight_layout()
    plt.savefig("factorial_heatmaps.png", dpi=150)
    plt.show()
