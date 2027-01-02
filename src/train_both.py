import numpy as np
import csv
from datetime import datetime

from agent import (
    SoftmaxGuard,
    StateDependentSoftmaxGuard,
    train,
    evaluate
)

from env import MuseumHeistEnv
from museum import topologies


# ============================================================
# EXPERIMENT PARAMETERS
# ============================================================

EPISODES = 80_000
BATCH_SIZE = 32

TAU = 0.7
GUARD_LR = 0.2

EVAL_EPISODES = 5_000

SEEDS = range(5)


# ============================================================
# ENVIRONMENT CONSTRUCTION
# ============================================================

MAPS = topologies()

def make_env(topology, beta=2.0):
    return MuseumHeistEnv(
        museum=MAPS[topology],
        beta=beta
    )


# ============================================================
# TRAIN AND EVALUATE BOTH GUARDS
# ============================================================

def run_comparison(topology, seed):

    # Separate environments, same topology and beta.
    env_original = make_env(topology)
    env_alert = make_env(topology)

    # Determine number of available camera rooms.
    n_rooms = env_original.action_space.n

    # --------------------------------------------------------
    # Original state-independent guard
    # --------------------------------------------------------

    guard_original = SoftmaxGuard(
        n_rooms=n_rooms,
        tau=TAU,
        lr=GUARD_LR,
        seed=seed
    )

    train(
        env_original,
        guard_original,
        episodes=EPISODES,
        batch_size=BATCH_SIZE,
        seed=seed
    )

    original_results = evaluate(
        env_original,
        guard_original,
        episodes=EVAL_EPISODES,
        seed=seed + 10_000
    )

    # --------------------------------------------------------
    # State-dependent alert guard
    # --------------------------------------------------------

    guard_alert = StateDependentSoftmaxGuard(
        n_rooms=n_rooms,
        tau=TAU,
        lr=GUARD_LR,
        seed=seed
    )

    train(
        env_alert,
        guard_alert,
        episodes=EPISODES,
        batch_size=BATCH_SIZE,
        seed=seed
    )

    alert_results = evaluate(
        env_alert,
        guard_alert,
        episodes=EVAL_EPISODES,
        seed=seed + 10_000
    )

    return {
        "original": original_results,
        "alert": alert_results,
        "guard_original": guard_original,
        "guard_alert": guard_alert
    }

# save results to CSV file
def save_results(results, filename=None):
    """Save experiment results to a CSV file."""

    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"train_both_results_{timestamp}.csv"

    fieldnames = [
        "topology",
        "agent",
        "catch_rate",
        "ci_halfwidth",
        "mean_rounds",
    ]

    with open(filename, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {filename}")


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    results = []

    for topology in MAPS:
        print(f"\nTopology: {topology}")

        for agent_name, guard in [
            ("State-independent", SoftmaxGuard(MAPS[topology].n_rooms)),
            ("State-dependent", StateDependentSoftmaxGuard(MAPS[topology].n_rooms)),
        ]:
            env = make_env(topology)

            train(env, guard, episodes=80_000, batch_size=32, seed=0)

            catch_rate, ci_halfwidth, mean_rounds = evaluate(
                env, guard, episodes=5_000, seed=12345
            )

            print(
                f"{agent_name}: "
                f"catch rate={catch_rate:.3f} "
                f"+/- {ci_halfwidth:.3f}, "
                f"mean rounds={mean_rounds:.2f}"
            )

            results.append({
                "topology": topology,
                "agent": agent_name,
                "catch_rate": catch_rate,
                "ci_halfwidth": ci_halfwidth,
                "mean_rounds": mean_rounds,
            })

    save_results(results)


if __name__ == "__main__":
    results = main()
