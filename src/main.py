from experiments import print_factorial_summary, run_factorial_experiment, save_results_csv, plot_factorial_heatmaps

def main():
    results = run_factorial_experiment(
        temperatures=(0.2, 0.5, 1.0, 2.0, 5.0),
        prudence_values=(0.0, 0.5, 1.0, 2.0, 5.0),
        seeds=(0, 1, 2),
        training_batches=1000,
        batch_size=20,
        evaluation_episodes=500,
    )
    print_factorial_summary(results)
    save_results_csv(results, "factorial_experiment_results_2.csv")
    plot_factorial_heatmaps("factorial_experiment_results_2.csv")
    return results


if __name__ == "__main__":
    main()
