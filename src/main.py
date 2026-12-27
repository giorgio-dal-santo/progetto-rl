from environment import MuseumEnvironment
from experiments import (
    create_bottleneck_museum,
    create_walled_museum,
    run_baseline_experiment,
    run_prudence_experiment,
    run_temperature_experiment,
    run_topology_experiment,
)
from training import plot_training_progress


def main():
    rows = 3
    cols = 3

    open_museum = MuseumEnvironment(rows, cols)

    # 1. Baseline comparison
    training_rewards, trained_agent, baseline_results = (
        run_baseline_experiment(open_museum)
    )
    trained_agent.visualize_policy(rows, cols)
    plot_training_progress(training_rewards)

    # 2. Museum topology
    walled_museum = create_walled_museum()
    bottleneck_museum = create_bottleneck_museum()

    topology_results = {
        "Open": run_topology_experiment(open_museum, "Open museum"),
        "Walls": run_topology_experiment(walled_museum, "Museum with walls"),
        "Bottleneck": run_topology_experiment(
            bottleneck_museum,
            "Museum with bottleneck",
        ),
    }

    # 3. Temperature
    temperature_results = run_temperature_experiment(
        open_museum,
        temperatures=[0.2, 0.5, 1.0, 2.0, 5.0],
    )

    # 4. Thief prudence
    prudence_results = run_prudence_experiment(
        open_museum,
        prudence_values=[0, 0.5, 1, 2, 5],
    )

    return {
        "baseline": baseline_results,
        "topology": topology_results,
        "temperature": temperature_results,
        "prudence": prudence_results,
    }


if __name__ == "__main__":
    main()