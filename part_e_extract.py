import json
from pathlib import Path

import pandas as pd

from contract import (
    clean_for_prompt,
    build_prompt,
    parse,
    check
)

from mock_llm import mock_extract


OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)


CATEGORY_MAP = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other"
}


def save_json(filename, data):

    with open(
        OUTPUT / filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(data, file, indent=4)


# ==================================================
# VALIDATED EXTRACTION WITH RETRIES
# ==================================================

def extract(ticket_id, text, max_attempts):

    feedback = ""

    prompt_chars = 0

    failure_reason = ""

    text = clean_for_prompt(text)

    for attempt in range(
        1,
        max_attempts + 1
    ):

        prompt = build_prompt(
            text,
            feedback
        )

        prompt_chars += len(prompt)

        raw = mock_extract(
            prompt,
            ticket_id,
            attempt
        )

        try:

            result = parse(raw)

        except ValueError as exc:

            failure_reason = "parse"

            feedback = (
                "Your previous response was invalid: "
                f"{exc}. Return only a JSON object."
            )

            continue

        problems = check(result)

        if problems:

            failure_reason = "validation"

            feedback = (
                "Your previous response was invalid: "
                + "; ".join(problems)
            )

            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": prompt_chars
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": failure_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars
    }


# ==================================================
# RUN EXTRACTION EXPERIMENT
# ==================================================

def run_extraction():

    tickets = pd.read_csv(
        "data/clean/tickets.csv"
    )

    sample = (
        tickets
        .sort_values("ticket_id")
        .head(300)
        .copy()
    )

    sample["clean_text"] = (
        sample["text"]
        .map(clean_for_prompt)
    )

    chars_before = int(
        sample["text"]
        .str.len()
        .sum()
    )

    chars_after = int(
        sample["clean_text"]
        .str.len()
        .sum()
    )

    cleaning_report = {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "reduction_pct": round(
            100 * (
                chars_before - chars_after
            ) / chars_before,
            2
        )
    }

    save_json(
        "prompt_cleaning.json",
        cleaning_report
    )

    tradeoff_rows = []

    selected_results = None

    for max_attempts in [1, 2, 3]:

        records = []

        for ticket in sample.itertuples(
            index=False
        ):

            result = extract(
                ticket.ticket_id,
                ticket.clean_text,
                max_attempts
            )

            records.append(result)

        report = pd.DataFrame(records)

        accepted = int(
            report["status"]
            .eq("accepted")
            .sum()
        )

        rejected = int(
            report["status"]
            .eq("rejected")
            .sum()
        )

        tradeoff_rows.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": (
                report["attempts"].sum()
                / len(sample)
            ),
            "prompt_chars": int(
                report["prompt_chars"].sum()
            )
        })

        if max_attempts == 2:

            selected_results = report.drop(
                columns=["prompt_chars"]
            )

    tradeoff = pd.DataFrame(
        tradeoff_rows
    )

    tradeoff.to_csv(
        OUTPUT / "extraction_tradeoff.csv",
        index=False
    )

    selected_results.to_csv(
        OUTPUT / "extraction_results.csv",
        index=False
    )

    # Evaluate extraction quality.

    accepted_results = selected_results[
        selected_results["status"]
        == "accepted"
    ].copy()

    accepted_results = accepted_results.merge(
        sample[
            ["ticket_id", "category"]
        ],
        on="ticket_id",
        validate="one_to_one"
    )

    accepted_results["expected_issue"] = (
        accepted_results["category"]
        .str.lower()
        .map(CATEGORY_MAP)
    )

    agreement = (
        accepted_results["issue_type"]
        ==
        accepted_results["expected_issue"]
    ).mean()

    quality_report = {
        "accepted": int(
            len(accepted_results)
        ),
        "issue_type_agreement": float(
            agreement
        )
    }

    save_json(
        "extraction_quality.json",
        quality_report
    )

    print("\n========== EXTRACTION TRADEOFF ==========")

    print(
        tradeoff.to_string(index=False)
    )

    print("\n========== PROMPT CLEANING ==========")

    print(
        json.dumps(
            cleaning_report,
            indent=4
        )
    )

    print("\n========== EXTRACTION QUALITY ==========")

    print(
        json.dumps(
            quality_report,
            indent=4
        )
    )

    print("\n========== ACCEPTED ATTEMPTS ==========")

    print(
        accepted_results["attempts"]
        .value_counts()
        .sort_index()
    )

    print("\n========== REJECTED TICKETS ==========")

    print(
        selected_results[
            selected_results["status"]
            == "rejected"
        ].to_string(index=False)
    )


if __name__ == "__main__":

    run_extraction()