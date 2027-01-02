"""Thief prudence by topology, with tau=1."""
from studies.common import TAU0, BETAS, run
from studies.runner import run_study


def main():
    run_study("prudence", BETAS,
              lambda name, beta, seed, ep: run(name, TAU0, beta, seed, ep),
              "Thief prudence × topology (tau=1)", "beta")


if __name__ == "__main__":
    main()
