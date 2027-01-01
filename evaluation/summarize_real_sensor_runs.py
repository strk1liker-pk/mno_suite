"""Command-line entry point for release-level response summaries."""

if __package__:
    from .summarize_real_sensor_holdout_runs import main
else:
    from summarize_real_sensor_holdout_runs import main


if __name__ == "__main__":
    main()
