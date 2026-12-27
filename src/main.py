from experiments import (
    print_factorial_summary,
    run_batch_size_experiment,
    run_factorial_experiment,
    run_training_stability_experiment,
    select_batch_size,
    select_stable_training_setting,
    save_results_csv,
    plot_factorial_heatmaps
)


def main():
    # A: fix the reference condition while varying training duration and rate.
    stability = run_training_stability_experiment(
        training_batches=(500, 1000, 2000, 5000),
        learning_rates=(0.001, 0.005, 0.01, 0.05),
        seeds=range(5),
        temperature=1.0,
        beta=1.0,
        batch_size=20,
    )
    selected_batches, selected_rate = select_stable_training_setting(stability)
    print(
        f"\nSelected from A: {selected_batches} training batches, "
        f"learning rate {selected_rate:g}"
    )

    # B: retain A's selected learning rate and duration, vary batch size.
    batch_results = run_batch_size_experiment(
        training_batches=selected_batches,
        learning_rate=selected_rate,
        batch_sizes=(10, 20, 50),
        seeds=range(5),
        temperature=1.0,
        beta=1.0,
    )
    selected_batch_size = select_batch_size(batch_results)
    print(f"Selected from B: batch size {selected_batch_size}")

    # C: use the selected training settings for the full interaction sweep.
    factorial = run_factorial_experiment(
        temperatures=(0.2, 0.5, 1.0, 2.0, 5.0),
        prudence_values=(0.0, 0.5, 1.0, 2.0, 5.0),
        seeds=range(5),
        training_batches=selected_batches,
        batch_size=selected_batch_size,
        learning_rate=selected_rate,
        evaluation_episodes=500,
    )
    print_factorial_summary(factorial)
    save_results_csv(factorial, "factorial_experiment_results_2.csv")
    plot_factorial_heatmaps("factorial_experiment_results_2.csv")
    return {
        "training_stability": stability,
        "selected_training": {
            "batches": selected_batches,
            "learning_rate": selected_rate,
            "batch_size": selected_batch_size,
        },
        "batch_size": batch_results,
        "factorial": factorial,
    }
    


if __name__ == "__main__":
    main()
