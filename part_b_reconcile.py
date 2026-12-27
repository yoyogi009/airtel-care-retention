# SQLite rounds exact halves away from zero,
# whereas pandas rounds to the even digit.
# A difference of 0.01 can therefore occur.

import sqlite3
import pandas as pd
import numpy as np
import duckdb
import time
import shutil
from pathlib import Path


con = sqlite3.connect("data/care.db")
con.execute("PRAGMA foreign_keys = ON")

subscribers = pd.read_sql_query(
    "SELECT * FROM subscribers", con
)

plans = pd.read_sql_query(
    "SELECT * FROM plans", con
)

tickets = pd.read_sql_query(
    "SELECT * FROM tickets", con
)

monthly_usage = pd.read_sql_query(
    "SELECT * FROM monthly_usage", con
)


def load_queries():
    content = Path("queries.sql").read_text(
        encoding="utf-8"
    )

    queries = {}

    for block in content.split("-- name:")[1:]:
        name, sql = block.strip().split("\n", 1)
        queries[name.strip()] = sql.strip()

    return queries


queries = load_queries()


def pandas_q02():
    merged = subscribers.merge(
        plans,
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby("plan_id")
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean")
        )
        .reset_index()
    )

    result["churn_rate_pct"] *= 100

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


def pandas_q03():
    counts = (
        subscribers.groupby("plan_id")
        .size()
        .reset_index(name="subscribers")
    )

    result = plans[
        ["plan_id", "plan_name"]
    ].merge(
        counts,
        on="plan_id",
        how="left"
    )

    result["subscribers"] = (
        result["subscribers"].fillna(0).astype(int)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


def pandas_q05():
    billing = set(
        tickets.loc[
            tickets["category"] == "billing",
            "subscriber_id"
        ]
    )

    router = set(
        tickets.loc[
            tickets["category"] == "router",
            "subscriber_id"
        ]
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])


def pandas_q07():
    df = subscribers[
        ["city", "subscriber_id", "monthly_charges_inr"]
    ].copy()

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df["row_num"] = df.groupby("city").cumcount() + 1

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
    )

    return df.loc[
        df["row_num"] <= 3
    ].reset_index(drop=True)


def pandas_q08():
    df = monthly_usage.copy()

    df = df.sort_values(
        ["subscriber_id", "month"]
    )

    df["usage_sep_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .shift(1)
    )

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(lambda s: s.rolling(3).mean())
        .round(2)
    )

    df["usage_change_pct"] = (
        100 * (
            df["data_gb"] - df["usage_sep_gb"]
        ) / df["usage_sep_gb"].replace(0, np.nan)
    ).round(2)

    df = df.loc[df["month"] == "2026-10"].copy()

    df = df.rename(
        columns={"data_gb": "usage_oct_gb"}
    )

    columns = [
        "subscriber_id",
        "usage_oct_gb",
        "usage_sep_gb",
        "usage_change_pct",
        "usage_3m_avg_gb"
    ]

    return (
        df[columns]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def duckdb_q07():
    return duckdb.sql(
        queries["q07_top_per_city"]
    ).df()


def duckdb_q08():
    return duckdb.sql(
        queries["q08_usage_trend"]
    ).df()


def compare_frames(sql_df, other_df):
    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    if sql_df.shape != other_df.shape:
        return False

    if list(sql_df.columns) != list(other_df.columns):
        return False

    for column in sql_df.columns:

        if pd.api.types.is_numeric_dtype(sql_df[column]):
            matched = np.isclose(
                sql_df[column].to_numpy(dtype=float),
                other_df[column].to_numpy(dtype=float),
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True
            ).all()

        else:
            matched = (
                sql_df[column].fillna("").astype(str)
                ==
                other_df[column].fillna("").astype(str)
            ).all()

        if not matched:
            return False

    return True


def run_reconciliation():
    comparisons = [
        ("q02_plan_summary", "pandas", pandas_q02),
        ("q03_plan_leftjoin", "pandas", pandas_q03),
        ("q05_set_operations", "pandas", pandas_q05),
        ("q07_top_per_city", "pandas", pandas_q07),
        ("q08_usage_trend", "pandas", pandas_q08),
        ("q07_top_per_city", "duckdb", duckdb_q07)
    ]

    results = []

    for query_name, engine, function in comparisons:
        sql_df = pd.read_sql_query(
            queries[query_name], con
        )

        other_df = function()

        results.append({
            "query": query_name.split("_")[0],
            "engine": engine,
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": compare_frames(sql_df, other_df)
        })

    report = pd.DataFrame(
        results,
        columns=[
            "query",
            "engine",
            "rows_sql",
            "rows_other",
            "match"
        ]
    )

    report.to_csv(
        "outputs/sql_pandas_reconciliation.csv",
        index=False
    )

    return report


def measure_time(function):
    start = time.perf_counter()
    function()
    return time.perf_counter() - start


def run_engine_comparison():
    tasks = [
        (
            "sqlite", "q07",
            lambda: pd.read_sql_query(
                queries["q07_top_per_city"], con
            )
        ),
        ("pandas", "q07", pandas_q07),
        ("duckdb", "q07", duckdb_q07),
        (
            "sqlite", "q08",
            lambda: pd.read_sql_query(
                queries["q08_usage_trend"], con
            )
        ),
        ("pandas", "q08", pandas_q08),
        ("duckdb", "q08", duckdb_q08)
    ]

    results = []

    for engine, query, function in tasks:
        seconds = measure_time(function)

        results.append({
            "engine": engine,
            "query": query,
            "seconds": seconds
        })

    report = pd.DataFrame(
        results,
        columns=["engine", "query", "seconds"]
    )

    report.to_csv(
        "outputs/engine_comparison.csv",
        index=False
    )

    return report


def count_unpaged_q01():
    sql = queries["q01_filter"].split("LIMIT")[0]

    result = pd.read_sql_query(sql, con)

    Path("outputs/q01_unpaged_rows.txt").write_text(
        str(len(result)) + "\n",
        encoding="utf-8"
    )

    return len(result)


if __name__ == "__main__":

    try:
        reconciliation = run_reconciliation()

        print("\n========== RECONCILIATION ==========")
        print(reconciliation.to_string(index=False))

        timings = run_engine_comparison()

        print("\n========== ENGINE COMPARISON ==========")
        print(timings.to_string(index=False))

        unpaged_count = count_unpaged_q01()

        print("\nQ01 unpaged rows:", unpaged_count)

        shutil.copyfile(
            "outputs/sql_q09_features.csv",
            "outputs/subscriber_features.csv"
        )

        features = pd.read_csv(
            "outputs/subscriber_features.csv"
        )

        print("\n========== FEATURE TABLE ==========")
        print("Shape:", features.shape)

        print("\nMissing values:")
        print(features.isna().sum())

        print("\nFeature totals:")
        print(
            features[
                [
                    "tickets_90d",
                    "high_priority_tickets",
                    "churned"
                ]
            ].sum()
        )

    finally:
        con.close()