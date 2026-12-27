import json
from pathlib import Path

import pandas as pd


OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)


QUEUE_SIZE = 25


URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}


RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}


# ==================================================
# LOAD AND JOIN DATA
# ==================================================

def load_queue_data():

    extractions = pd.read_csv(
        OUTPUT / "extraction_results.csv"
    )

    tickets = pd.read_csv(
        "data/clean/tickets.csv"
    )

    scores = pd.read_csv(
        OUTPUT / "churn_scores.csv"
    )

    features = pd.read_csv(
        OUTPUT / "subscriber_features.csv"
    )

    accepted = extractions[
        extractions["status"]
        == "accepted"
    ].copy()

    merged = accepted.merge(
        tickets[
            [
                "ticket_id",
                "subscriber_id",
                "created_at"
            ]
        ],
        on="ticket_id",
        how="inner",
        validate="one_to_one"
    )

    merged = merged.merge(
        scores,
        on="subscriber_id",
        how="inner",
        validate="many_to_one"
    )

    merged["created_at"] = pd.to_datetime(
        merged["created_at"]
    )

    merged["urgency_rank"] = (
        merged["urgency"]
        .map(URGENCY_ORDER)
    )

    merged["risk_rank"] = (
        merged["risk_band"]
        .map(RISK_ORDER)
    )

    assert len(merged) == len(accepted)

    assert merged["urgency_rank"].notna().all()

    assert merged["risk_rank"].notna().all()

    return merged, features


# ==================================================
# BUILD QUEUES
# ==================================================

def build_queues(data):

    urgency_only = (
        data.sort_values(
            [
                "urgency_rank",
                "created_at",
                "ticket_id"
            ]
        )
        .head(QUEUE_SIZE)
        .copy()
    )

    risk_aware = (
        data.sort_values(
            [
                "urgency_rank",
                "risk_rank",
                "created_at",
                "ticket_id"
            ]
        )
        .head(QUEUE_SIZE)
        .copy()
    )

    return urgency_only, risk_aware


# ==================================================
# EVALUATE DISTINCT SUBSCRIBERS
# ==================================================

def evaluate_queue(queue, features):

    subscriber_ids = (
        queue["subscriber_id"]
        .drop_duplicates()
    )

    selected = features[
        features["subscriber_id"]
        .isin(subscriber_ids)
    ]

    return {
        "distinct_subscribers": int(
            len(selected)
        ),
        "churn_rate": float(
            selected["churned"].mean()
        )
    }


# ==================================================
# MAIN QUEUE EXPERIMENT
# ==================================================

def run_queue_evaluation():

    data, features = load_queue_data()

    urgency_only, risk_aware = (
        build_queues(data)
    )

    output_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]

    priority_queue = risk_aware[
        output_columns
    ]

    priority_queue.to_csv(
        OUTPUT / "priority_queue.csv",
        index=False
    )

    base_churn_rate = float(
        features["churned"].mean()
    )

    urgency_metrics = evaluate_queue(
        urgency_only,
        features
    )

    risk_metrics = evaluate_queue(
        risk_aware,
        features
    )

    low_band_tickets = int(
        urgency_only["risk_band"]
        .eq("Low")
        .sum()
    )

    evaluation = {
        "base_churn_rate": base_churn_rate,

        "urgency_only_distinct_subscribers":
            urgency_metrics[
                "distinct_subscribers"
            ],

        "urgency_only_churn_rate":
            urgency_metrics[
                "churn_rate"
            ],

        "risk_aware_distinct_subscribers":
            risk_metrics[
                "distinct_subscribers"
            ],

        "risk_aware_churn_rate":
            risk_metrics[
                "churn_rate"
            ],

        "risk_aware_lift":
            risk_metrics["churn_rate"]
            / base_churn_rate,

        "urgency_only_low_band_tickets":
            low_band_tickets
    }

    with open(
        OUTPUT / "queue_evaluation.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evaluation,
            file,
            indent=4
        )

    print("\n========== PRIORITY QUEUE ==========")

    print(
        priority_queue.to_string(
            index=False
        )
    )

    print("\n========== QUEUE EVALUATION ==========")

    print(
        json.dumps(
            evaluation,
            indent=4
        )
    )

    print(
        "\nPriority queue rows:",
        len(priority_queue)
    )


if __name__ == "__main__":

    run_queue_evaluation()