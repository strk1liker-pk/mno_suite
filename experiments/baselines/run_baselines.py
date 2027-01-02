"""Train the LMO, PINN, RecFNO and LSTM baselines with the core loss settings."""

from experiments.baselines.run_extended_baselines import main as run_suite


def main() -> None:
    run_suite(core=True)


if __name__ == "__main__":
    main()
