from __future__ import annotations

import argparse

from .train_claim_model import print_training_summary, train_claim_model


def train_risk_model(
    random_state: int = 42,
    target_strategy: str = "auto",
    max_training_rows: int | None = None,
    tuning_rows: int = 16000,
    use_smote: bool = False,
    split_strategy: str = "auto",
):
    del target_strategy
    del max_training_rows
    del tuning_rows
    del use_smote
    return train_claim_model(random_state=random_state, split_strategy=split_strategy)


def train_risk_model_fast_diagnostic(
    random_state: int = 42,
    target_strategy: str = "auto",
    max_training_rows: int = 12000,
    tuning_rows: int = 4000,
    use_smote: bool = False,
    split_strategy: str = "auto",
):
    del target_strategy
    del max_training_rows
    del tuning_rows
    del use_smote
    return train_claim_model(random_state=random_state, split_strategy=split_strategy)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compatibility wrapper: the legacy analytics_target workflow has been retired. "
        "This command now trains the simplified diagnostic risk baseline."
    )
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--split-strategy",
        choices=["auto", "time", "stratified"],
        default="auto",
        help="Use time-based validation when reliable dates exist, otherwise stratified random split.",
    )
    args = parser.parse_args()

    print("Legacy analytics_target training has been removed from the default workflow.")
    print("Running the simplified diagnostic-risk baseline instead.")
    metrics = train_claim_model(
        random_state=args.random_state,
        split_strategy=args.split_strategy,
    )
    print_training_summary(metrics)


if __name__ == "__main__":
    main()
