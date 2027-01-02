"""Museum topology study: tau=1, beta=2."""
from studies.common import TAU0, BETA0, run
from studies.runner import run_study


def main():
    run_study("topology", (BETA0,),
              lambda name, beta, seed, ep: run(name, TAU0, beta, seed, ep),
              "Museum topology (tau=1, beta=2)", "beta")


if __name__ == "__main__":
    main()
