import pandas as pd
import numpy as np
import json
import hashlib
import random

from schema_check import validate_dataset
from pathlib import Path
from mock_api import MockTicketAPI
from part_a_ingest import fetch_all

raw = pd.read_csv(
    "data/raw_subscribers.csv",
    dtype=str,
    keep_default_na=False
)

plans = pd.read_csv(
    "data/plans.csv",
    dtype=str,
    keep_default_na=False
)

# print("Dataset shape:")
# print(raw.shape)

# print("\nColumn names:")
# print(raw.columns.tolist())

# print("\nFirst five records:")
# print(raw.head())

# print("\nData types:")
# print(raw.dtypes)

total_rows = len(raw)

print("Total rows:", total_rows)

exact_duplicates = raw.duplicated().sum()

print("Exact duplicates:", exact_duplicates)

after_exact = raw.drop_duplicates()
key_duplicates = after_exact.duplicated(
    subset=["subscriber_id"]
).sum()

print("Key duplicates:", key_duplicates)

def missing_mask(series):
    return series.str.strip().isin(
        ["", "NA", "null", "None"]
    )

missing_tenure = missing_mask(
    raw["tenure_months"]
).sum()

missing_charges = missing_mask(
    raw["monthly_charges_inr"]
).sum()

missing_support_calls = missing_mask(
    raw["support_calls_30d"]
).sum()

missing_plan = missing_mask(
    raw["plan_id"]
).sum()

print("Missing tenure:", missing_tenure)
print("Missing charges:", missing_charges)
print("Missing support calls:", missing_support_calls)
print("Missing plan:", missing_plan)

contract_distinct = raw["contract"].nunique()

city_distinct = raw["city"].nunique()

print("Distinct raw contracts:", contract_distinct)
print("Distinct raw cities:", city_distinct)
# print(raw["contract"].unique())
# print(raw["city"].unique())

tenure = pd.to_numeric(
    raw["tenure_months"],
    errors="coerce"
)

charges = pd.to_numeric(
    raw["monthly_charges_inr"],
    errors="coerce"
)

total_billed = pd.to_numeric(
    raw["total_billed_inr"],
    errors="coerce"
)

tenure_out_of_range = (
    (tenure < 1) | (tenure > 72)
).sum()
print("Tenure out of range:", tenure_out_of_range)

charges_not_positive = (charges <= 0).sum()
print("Monthly charges not positive:", charges_not_positive)

valid_billing_mask = (
    tenure.between(1, 72) &
    (charges > 0)
)
expected_billing = tenure * charges
billing_mismatch_mask = (
    valid_billing_mask &
    ~np.isclose(
        total_billed,
        expected_billing,
        atol=0.01,
        rtol=0
    )
)

billing_mismatch = billing_mismatch_mask.sum()
print("Billing total mismatch:", billing_mismatch)

signup_dates = pd.to_datetime(
    raw["signup_date"],
    errors="coerce"
)

unparseable_dates = signup_dates.isna().sum()
print("Unparseable signup dates:", unparseable_dates)

valid_plan_ids = set(plans["plan_id"])
print(sorted(valid_plan_ids))

unknown_plan_mask = (
    ~missing_mask(raw["plan_id"]) &
    ~raw["plan_id"].str.strip().isin(valid_plan_ids)
)

unknown_plan_ids = unknown_plan_mask.sum()
print("Unknown plan IDs:", unknown_plan_ids)

audit = {
    "rows": total_rows,
    "exact_duplicate_rows": exact_duplicates,
    "key_duplicate_rows_after_exact": key_duplicates,
    "missing_tenure_months": missing_tenure,
    "missing_monthly_charges_inr": missing_charges,
    "missing_support_calls_30d": missing_support_calls,
    "missing_plan_id": missing_plan,
    "contract_distinct_raw": contract_distinct,
    "city_distinct_raw": city_distinct,
    "tenure_out_of_range": tenure_out_of_range,
    "monthly_charges_not_positive": charges_not_positive,
    "billing_total_mismatch": billing_mismatch,
    "unparseable_signup_date": unparseable_dates,
    "unknown_plan_id": unknown_plan_ids
}

audit_df = pd.DataFrame(
    audit.items(),
    columns=["check", "value"]
)
print(audit_df.to_string(index=False))
Path("outputs").mkdir(
    parents=True,
    exist_ok=True
)

audit_df.to_csv(
    "outputs/audit_report.csv",
    index=False
)

raw_validation = validate_dataset(
    raw,
    stage="raw"
)

print("\nRaw schema validation:")
print(raw_validation.to_string(index=False))

raw_validation.to_csv(
    "outputs/validation_report.csv",
    index=False
)

def normalize_subscribers(raw):
    df = raw.copy()
    for column in df.columns:
        df[column] = (
            df[column]
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
    missing_values = ["", "NA", "null", "None"]

    for column in df.columns:
        if column != "cancellation_reason":
            df[column] = df[column].replace(
                missing_values,
                np.nan
            )
    df["name"] = df["name"].str.title()
    df["phone"] = (
        df["phone"]
        .str.replace(r"\D", "", regex=True)
        .str[-10:]
    )
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({
            "mnth-to-month": "month-to-month"
        })
    )
    df["city"] = df["city"].str.title()
    return df


# normalized = normalize_subscribers(raw)
# print("\nNormalization results:")

# print("Raw shape:", raw.shape)
# print("Normalized shape:", normalized.shape)
# print(
#     "Normalized contracts:",
#     sorted(normalized["contract"].unique())
# )

# print(
#     "Distinct contracts:",
#     normalized["contract"].nunique()
# )
# print(
#     "Normalized cities:",
#     sorted(normalized["city"].unique())
# )

# print(
#     "Distinct cities:",
#     normalized["city"].nunique()
# )
# valid_phones = normalized["phone"].str.fullmatch(
#     r"\d{10}",
#     na=False
# )

# print("Valid phone numbers:", valid_phones.sum())
# print("Invalid phone numbers:", (~valid_phones).sum())
# print(
#     "Missing tenure:",
#     normalized["tenure_months"].isna().sum()
# )

# print(
#     "Missing charges:",
#     normalized["monthly_charges_inr"].isna().sum()
# )

# print(
#     "Missing support calls:",
#     normalized["support_calls_30d"].isna().sum()
# )

# print(
#     "Missing plan:",
#     normalized["plan_id"].isna().sum()
# )
# print(
#     "Original distinct contracts:",
#     raw["contract"].nunique()
# )

# print(
#     "Original distinct cities:",
#     raw["city"].nunique()
# )

def remove_duplicates(df):
    df = df.copy()

    log = {}

    # Step 1: Remove exact duplicates
    before = len(df)

    df = df.drop_duplicates(keep="first")

    log["exact_duplicates_dropped"] = before - len(df)

    # Step 2: Preserve original row order
    df["_original_order"] = np.arange(len(df))

    # Step 3: Convert last_updated into datetime
    df["last_updated"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    # Step 4: Sort records
    df = df.sort_values(
        by=[
            "subscriber_id",
            "last_updated",
            "_original_order"
        ],
        ascending=True,
        na_position="first"
    )

    # Step 5: Remove stale subscriber records
    before = len(df)

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    )

    log["stale_key_duplicates_dropped"] = before - len(df)

    # Step 6: Remove temporary column
    df = df.drop(columns=["_original_order"])

    return df, log

# test duplicate removal
# deduplicated, duplicate_log = remove_duplicates(normalized)

# print("\nDuplicate removal results:")

# print(
#     "Exact duplicates dropped:",
#     duplicate_log["exact_duplicates_dropped"]
# )

# print(
#     "Stale key duplicates dropped:",
#     duplicate_log["stale_key_duplicates_dropped"]
# )

# print("Remaining rows:", len(deduplicated))

# print(
#     "Unique subscriber IDs:",
#     deduplicated["subscriber_id"].nunique()
# )

def reject_invalid_subscribers(df, plans):
    df = df.copy()

    # Step 1: Get valid plan IDs
    valid_plan_ids = set(plans["plan_id"])

    # Step 2: Identify missing plan IDs
    missing_plan_mask = df["plan_id"].isna()

    # Step 3: Identify unknown plan IDs
    unknown_plan_mask = (
        df["plan_id"].notna()
        & ~df["plan_id"].isin(valid_plan_ids)
    )

    # Step 4: Combine rejection conditions
    rejected_mask = missing_plan_mask | unknown_plan_mask

    # Step 5: Initialize rejection records
    rejected_rows = []

    # Step 6: Record subscribers with missing plans
    for subscriber_id in df.loc[
        missing_plan_mask, "subscriber_id"
    ]:
        rejected_rows.append({
            "entity": "subscriber",
            "record_id": subscriber_id,
            "reason": "missing_plan_id"
        })

    # Step 7: Record subscribers with unknown plans
    for subscriber_id in df.loc[
        unknown_plan_mask, "subscriber_id"
    ]:
        rejected_rows.append({
            "entity": "subscriber",
            "record_id": subscriber_id,
            "reason": "unknown_plan_id"
        })

    # Step 8: Keep only valid subscribers
    clean_df = df.loc[~rejected_mask].copy()

    return clean_df, rejected_rows

# valid_subscribers, rejected_subscribers = (
#     reject_invalid_subscribers(deduplicated, plans)
# )

# rejected_df = pd.DataFrame(
#     rejected_subscribers,
#     columns=["entity", "record_id", "reason"]
# )

# print("\nSubscriber rejection results:")

# print(
#     "Subscribers before rejection:",
#     len(deduplicated)
# )

# print(
#     "Rejected subscribers:",
#     len(rejected_df)
# )

# print(
#     "Remaining subscribers:",
#     len(valid_subscribers)
# )

# print("\nRejection reasons:")
# print(rejected_df["reason"].value_counts())

# print(
#     "\nUnique subscriber IDs:",
#     valid_subscribers["subscriber_id"].nunique()
# )

# print(
#     "Unique phone numbers:",
#     valid_subscribers["phone"].nunique()
# )

def convert_numeric_columns(df):
    df = df.copy()

    # Step 1: Define numerical columns
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    # Step 2: Convert strings into numbers
    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Step 3: Identify invalid tenure values
    invalid_tenure_mask = (
        (df["tenure_months"] < 1)
        | (df["tenure_months"] > 72)
    )

    # Step 4: Replace invalid tenure with NaN
    df.loc[
        invalid_tenure_mask,
        "tenure_months"
    ] = np.nan

    # Step 5: Identify invalid monthly charges
    invalid_charges_mask = (
        df["monthly_charges_inr"] <= 0
    )

    # Step 6: Replace invalid charges with NaN
    df.loc[
        invalid_charges_mask,
        "monthly_charges_inr"
    ] = np.nan

    return df

# numeric_subscribers = convert_numeric_columns(
#     valid_subscribers
# )

# print("\nNumerical conversion results:")

# print(
#     "Total subscribers:",
#     len(numeric_subscribers)
# )

# print(
#     "Missing tenure:",
#     numeric_subscribers["tenure_months"].isna().sum()
# )

# print(
#     "Missing monthly charges:",
#     numeric_subscribers["monthly_charges_inr"].isna().sum()
# )

# print(
#     "Missing support calls:",
#     numeric_subscribers["support_calls_30d"].isna().sum()
# )

def impute_missing_values(df):
    df = df.copy()

    log = {}

    # Step 1: Create imputation flags
    df["tenure_months_imputed"] = (
        df["tenure_months"].isna().astype(int)
    )

    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna().astype(int)
    )

    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna().astype(int)
    )

    # Step 2: Record imputation counts
    log["imputed_tenure_months"] = int(
        df["tenure_months_imputed"].sum()
    )

    log["imputed_monthly_charges_inr"] = int(
        df["monthly_charges_inr_imputed"].sum()
    )

    log["imputed_support_calls_30d"] = int(
        df["support_calls_30d_imputed"].sum()
    )

    # Step 3: Impute tenure using global median
    tenure_median = df["tenure_months"].median()

    df["tenure_months"] = (
        df["tenure_months"].fillna(tenure_median)
    )

    # Step 4: Calculate plan-wise monthly charge medians
    plan_medians = (
        df.groupby("plan_id")["monthly_charges_inr"]
        .transform("median")
    )

    # Step 5: Impute monthly charges
    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # Step 6: Impute support calls using global median
    support_median = df["support_calls_30d"].median()

    df["support_calls_30d"] = (
        df["support_calls_30d"].fillna(support_median)
    )

    # Step 7: Define integer columns
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    # Step 8: Validate and convert integer columns
    for column in integer_columns:
        if df[column].isna().any():
            raise ValueError(f"Missing values in {column}")

        if (df[column] % 1 != 0).any():
            raise ValueError(f"Fractional values in {column}")

        df[column] = df[column].astype(int)

    return df, log

# imputed_subscribers, imputation_log = (
#     impute_missing_values(numeric_subscribers)
# )

# print("\nImputation results:")

# for key, value in imputation_log.items():
#     print(f"{key}: {value}")

# print("\nRemaining missing values:")

# print(
#     imputed_subscribers[
#         [
#             "tenure_months",
#             "monthly_charges_inr",
#             "support_calls_30d"
#         ]
#     ].isna().sum()
# )

# print("\nNumerical data types:")

# print(
#     imputed_subscribers[
#         [
#             "tenure_months",
#             "monthly_charges_inr",
#             "support_calls_30d",
#             "retention_offer_declined",
#             "churned"
#         ]
#     ].dtypes
# )

# print("\nTotal subscribers:", len(imputed_subscribers))

def validate_signup_dates(df):
    df = df.copy()

    log = {}

    # Step 1: Parse signup dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    # Step 2: Flag invalid dates
    df["signup_date_invalid"] = (
        parsed_dates.isna().astype(int)
    )

    # Step 3: Record invalid date count
    log["signup_date_invalid_flagged"] = int(
        df["signup_date_invalid"].sum()
    )

    # Step 4: Format valid dates
    df["signup_date"] = (
        parsed_dates.dt.strftime("%Y-%m-%d")
        .fillna("")
    )

    return df, log

# date_validated_subscribers, date_log = (
#     validate_signup_dates(imputed_subscribers)
# )

# print("\nSignup date validation results:")

# print(
#     "Invalid signup dates:",
#     date_log["signup_date_invalid_flagged"]
# )

# print(
#     "Empty signup dates:",
#     (date_validated_subscribers["signup_date"] == "").sum()
# )

# print(
#     "Valid signup dates:",
#     (date_validated_subscribers["signup_date"] != "").sum()
# )

# print(
#     "Total subscribers:",
#     len(date_validated_subscribers)
# )

def flag_billing_mismatches(df):
    df = df.copy()

    log = {}

    # Step 1: Identify eligible subscribers
    eligible_mask = (
        (df["tenure_months_imputed"] == 0)
        & (df["monthly_charges_inr_imputed"] == 0)
    )

    # Step 2: Calculate expected billing totals
    expected_total = (
        df["tenure_months"]
        * df["monthly_charges_inr"]
    )

    # Step 3: Compare actual and expected totals
    mismatch_mask = ~np.isclose(
        df["total_billed_inr"],
        expected_total,
        atol=0.01,
        rtol=0
    )

    # Step 4: Flag eligible billing mismatches
    df["billing_mismatch"] = (
        eligible_mask & mismatch_mask
    ).astype(int)

    # Step 5: Record mismatch count
    log["billing_mismatch_flagged"] = int(
        df["billing_mismatch"].sum()
    )

    return df, log

# billing_validated_subscribers, billing_log = (
#     flag_billing_mismatches(date_validated_subscribers)
# )

# incorrect_flags = (
#     (
#         (billing_validated_subscribers["tenure_months_imputed"] == 1)
#         | (billing_validated_subscribers["monthly_charges_inr_imputed"] == 1)
#     )
#     & (billing_validated_subscribers["billing_mismatch"] == 1)
# )

# print("\nBilling mismatch results:")

# print(
#     "Billing mismatches flagged:",
#     billing_log["billing_mismatch_flagged"]
# )

# print(
#     "Subscribers without billing mismatch flags:",
#     (billing_validated_subscribers["billing_mismatch"] == 0).sum()
# )

# print(
#     "Total subscribers:",
#     len(billing_validated_subscribers)
# )

# print("Incorrect mismatch flags:", incorrect_flags.sum())

def finalize_subscribers(df):
    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    return (
        df[final_columns]
        .copy()
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )

def clean_tickets(valid_subscriber_ids):
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda s: None
    )

    tickets = pd.DataFrame(rows)

    orphan_mask = ~tickets["subscriber_id"].isin(
        valid_subscriber_ids
    )

    rejected = []

    for ticket_id in tickets.loc[orphan_mask, "ticket_id"]:
        rejected.append({
            "entity": "ticket",
            "record_id": ticket_id,
            "reason": "orphan_subscriber"
        })

    tickets = tickets.loc[~orphan_mask].copy()

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="coerce"
    )

    columns = [
        "ticket_id",
        "subscriber_id",
        "created_at",
        "category",
        "channel",
        "priority",
        "city",
        "agent_id",
        "resolution_hours",
        "text"
    ]

    tickets = (
        tickets[columns]
        .sort_values("ticket_id")
        .reset_index(drop=True)
    )

    return tickets, rejected

def clean_monthly_usage(valid_subscriber_ids):
    usage = pd.read_csv(
        "data/monthly_usage.csv",
        dtype=str,
        keep_default_na=False
    )

    orphan_mask = ~usage["subscriber_id"].isin(
        valid_subscriber_ids
    )

    rejected = []

    for _, row in usage.loc[orphan_mask].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                row["subscriber_id"] + "|" + row["month"]
            ),
            "reason": "orphan_subscriber"
        })

    usage = usage.loc[~orphan_mask].copy()

    usage["data_gb"] = pd.to_numeric(
        usage["data_gb"],
        errors="raise"
    )

    usage = (
        usage.sort_values(["subscriber_id", "month"])
        .reset_index(drop=True)
    )

    return usage, rejected

def calculate_sha256(file_path):
    return hashlib.sha256(
        Path(file_path).read_bytes()
    ).hexdigest()

def run_cleaning_pipeline():
    Path("data/clean").mkdir(
        parents=True,
        exist_ok=True
    )

    Path("outputs").mkdir(
        parents=True,
        exist_ok=True
    )

    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        "data/plans.csv",
        dtype=str,
        keep_default_na=False
    )

    normalized = normalize_subscribers(raw)

    deduplicated, duplicate_log = remove_duplicates(
        normalized
    )

    valid_subscribers, rejected_subscribers = (
        reject_invalid_subscribers(deduplicated, plans)
    )

    numeric_subscribers = convert_numeric_columns(
        valid_subscribers
    )

    imputed_subscribers, imputation_log = (
        impute_missing_values(numeric_subscribers)
    )

    date_validated, date_log = validate_signup_dates(
        imputed_subscribers
    )

    billing_validated, billing_log = (
        flag_billing_mismatches(date_validated)
    )

    subscribers = finalize_subscribers(
        billing_validated
    )

    subscribers.to_csv(
        "data/clean/subscribers.csv",
        index=False
    )

    valid_ids = set(subscribers["subscriber_id"])

    tickets, rejected_tickets = clean_tickets(
        valid_ids
    )

    usage, rejected_usage = clean_monthly_usage(
        valid_ids
    )

    tickets.to_csv(
        "data/clean/tickets.csv",
        index=False
    )

    usage.to_csv(
        "data/clean/monthly_usage.csv",
        index=False
    )

    rejected_rows = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    rejected_df = pd.DataFrame(
        rejected_rows,
        columns=["entity", "record_id", "reason"]
    )

    rejected_df.to_csv(
        "outputs/rejected_rows.csv",
        index=False
    )

    log = {
        **duplicate_log,

        "rejected_subscribers": len(
            rejected_subscribers
        ),

        **imputation_log,
        **billing_log,
        **date_log,

        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),

        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage)
    }

    return subscribers, log

def run_imputation_experiment(subscribers):
    eligible = subscribers.loc[
        subscribers["monthly_charges_inr_imputed"] == 0
    ].copy()

    eligible = (
        eligible.sort_values("subscriber_id")
        .reset_index(drop=True)
    )

    rng = random.Random(7)

    hidden_indices = rng.sample(
        range(len(eligible)),
        200
    )

    test = eligible.loc[hidden_indices].copy()

    train = eligible.drop(
        index=hidden_indices
    ).copy()

    actual = test["monthly_charges_inr"]

    global_mean = train["monthly_charges_inr"].mean()

    global_median = train["monthly_charges_inr"].median()

    plan_medians = (
        train.groupby("plan_id")["monthly_charges_inr"]
        .median()
    )

    plan_predictions = test["plan_id"].map(
        plan_medians
    )

    assert plan_predictions.notna().all()

    results = [
        {
            "strategy": "global_mean",
            "mae_inr": abs(actual - global_mean).mean()
        },
        {
            "strategy": "global_median",
            "mae_inr": abs(actual - global_median).mean()
        },
        {
            "strategy": "plan_median",
            "mae_inr": abs(actual - plan_predictions).mean()
        }
    ]

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        "outputs/imputation_experiment.csv",
        index=False
    )

    return result_df

if __name__ == "__main__":

    # First independent cleaning run
    subscribers, log1 = run_cleaning_pipeline()

    hash1 = calculate_sha256(
        "data/clean/subscribers.csv"
    )

    # Second independent cleaning run
    subscribers, log2 = run_cleaning_pipeline()

    hash2 = calculate_sha256(
        "data/clean/subscribers.csv"
    )

    assert hash1 == hash2, "Reproducibility failed"
    assert log1 == log2, "Cleaning logs differ"

    log2["sha256_run1"] = hash1
    log2["sha256_run2"] = hash2

    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(log2, file, indent=4)

    # Raw and clean schema validation
    raw = pd.read_csv(
        "data/raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    clean = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    raw_validation = validate_dataset(raw, "raw")

    clean_validation = validate_dataset(clean, "clean")

    validation_report = pd.concat(
        [raw_validation, clean_validation],
        ignore_index=True
    )

    validation_report.to_csv(
        "outputs/validation_report.csv",
        index=False
    )

    # Imputation experiment
    experiment = run_imputation_experiment(
        subscribers
    )

    print("\n========== CLEANING LOG ==========")

    print(json.dumps(log2, indent=4))

    print("\n========== VALIDATION ==========")

    print(validation_report.to_string(index=False))

    print("\n========== IMPUTATION EXPERIMENT ==========")

    print(experiment.to_string(index=False))

    print("\n========== FINAL DATA QUALITY ==========")

    print("Subscriber shape:", subscribers.shape)

    print(
        "Unique subscriber IDs:",
        subscribers["subscriber_id"].nunique()
    )

    print(
        "Unique phone numbers:",
        subscribers["phone"].nunique()
    )

    print(
        "Distinct contracts:",
        subscribers["contract"].nunique()
    )

    print(
        "Distinct cities:",
        subscribers["city"].nunique()
    )

    print(
        "Churned subscribers:",
        subscribers["churned"].sum()
    )

    print(
        "Autopay Yes:",
        (subscribers["autopay"] == "Yes").sum()
    )

    tickets = pd.read_csv(
        "data/clean/tickets.csv"
    )

    print(
        "Open tickets:",
        tickets["resolution_hours"].isna().sum()
    )

    incorrect_flags = (
        (
            (subscribers["tenure_months_imputed"] == 1)
            | (subscribers["monthly_charges_inr_imputed"] == 1)
        )
        & (subscribers["billing_mismatch"] == 1)
    )

    print(
        "Incorrect billing flags:",
        incorrect_flags.sum()
    )

    print(
        "Reproducibility passed:",
        hash1 == hash2
    )