"""Policy temperature by topology, with beta=2."""
from studies.common import BETA0, TAUS, run
from studies.runner import run_study


def main():
    run_study("temperature", TAUS,
              lambda name, tau, seed, ep: run(name, tau, BETA0, seed, ep),
              "Policy temperature × topology (beta=2)", "tau")


if __name__ == "__main__":
    main()
