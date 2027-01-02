import sys

from studies import topology, temperature, prudence


def main():
    for study in (topology, temperature, prudence):
        study.main()


if __name__ == "__main__":
    main()
