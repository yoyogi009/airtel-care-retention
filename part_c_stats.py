import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai"
]

ALPHA = 0.05

tickets = pd.read_csv("data/clean/tickets.csv")
agents = pd.read_csv("data/agents.csv")

tickets["created_at"] = pd.to_datetime(
    tickets["created_at"]
)

closed = tickets.dropna(
    subset=["resolution_hours"]
).copy()

values = closed["resolution_hours"].to_numpy()


# ==================================================
# 1. DESCRIPTIVE STATISTICS
# ==================================================

def run_descriptives():

    hours = closed["resolution_hours"]

    metrics = {
        "n": len(hours),
        "mean": hours.mean(),
        "median": hours.median(),
        "std_sample": hours.std(ddof=1),
        "std_population": hours.std(ddof=0),
        "skew": hours.skew(),
        "q1": hours.quantile(0.25),
        "q3": hours.quantile(0.75)
    }

    report = pd.DataFrame(
        metrics.items(),
        columns=["metric", "value"]
    )

    report["value"] = report["value"].round(2)

    report.to_csv(
        OUTPUT / "descriptives.csv",
        index=False
    )

    return report


# ==================================================
# 2. OUTLIER DETECTION
# ==================================================

def run_outliers():

    hours = closed["resolution_hours"]

    q1 = hours.quantile(0.25)
    q3 = hours.quantile(0.75)

    iqr = q3 - q1

    results = []

    for multiplier in [1.0, 1.5, 3.0]:

        upper_fence = q3 + multiplier * iqr

        count = int((hours > upper_fence).sum())

        results.append({
            "method": "IQR",
            "parameter": multiplier,
            "count": count
        })

    z_scores = (
        (hours - hours.mean()) /
        hours.std(ddof=0)
    )

    results.append({
        "method": "z-score",
        "parameter": 3,
        "count": int((z_scores.abs() > 3).sum())
    })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "outliers.csv",
        index=False
    )

    return report


# ==================================================
# 3. SAMPLING
# ==================================================

def city_tvd(sample):

    population_shares = closed[
        "city"
    ].value_counts(normalize=True)

    sample_shares = sample[
        "city"
    ].value_counts(normalize=True)

    sample_shares = sample_shares.reindex(
        population_shares.index,
        fill_value=0
    )

    return 0.5 * (
        sample_shares - population_shares
    ).abs().sum()


def run_sampling():

    population_mean = values.mean()

    srs = closed.sample(
        400,
        random_state=7
    )

    stratified = closed.groupby(
        "city",
        group_keys=False
    ).sample(
        frac=400 / len(closed),
        random_state=7
    )

    convenience = closed.sort_values(
        ["city", "ticket_id"]
    ).head(400)

    samples = {
        "srs": srs,
        "stratified": stratified,
        "convenience": convenience
    }

    results = []

    for method, sample in samples.items():

        results.append({
            "method": method,
            "n": len(sample),
            "mean_error": abs(
                sample["resolution_hours"].mean()
                - population_mean
            ),
            "city_tvd": city_tvd(sample)
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "sampling.csv",
        index=False
    )

    return report


# ==================================================
# 4. CENTRAL LIMIT THEOREM
# ==================================================

def run_clt():

    rng = np.random.default_rng(42)

    sample_means = []

    for _ in range(500):

        sample = rng.choice(
            values,
            size=50,
            replace=True
        )

        sample_means.append(sample.mean())

    sample_means = np.array(sample_means)

    empirical_sd = sample_means.std(ddof=1)

    theoretical_se = (
        values.std(ddof=0) / np.sqrt(50)
    )

    report = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(
            pd.Series(sample_means).skew()
        ),
        "skew_of_population": float(
            pd.Series(values).skew()
        )
    }

    with open(
        OUTPUT / "clt.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    return report


# ==================================================
# 5. HYPOTHESIS TESTS
# ==================================================

def one_sample_t(sample, null_mean):

    n = len(sample)

    statistic = (
        (np.mean(sample) - null_mean) /
        (np.std(sample, ddof=1) / np.sqrt(n))
    )

    df = n - 1

    p_value = 2 * stats.t.sf(
        abs(statistic),
        df
    )

    return statistic, df, p_value


def test_result(test_id, description,
                statistic, df, p_value):

    return {
        "test_id": test_id,
        "description": description,
        "statistic": float(statistic),
        "df": int(df),
        "p_value": float(p_value),
        "decision": (
            "reject_H0"
            if p_value < ALPHA
            else "fail_to_reject_H0"
        )
    }


def run_hypothesis_tests():

    results = []

    # T1: One-sample t-test

    t1, df1, p1 = one_sample_t(
        values,
        24
    )

    results.append(
        test_result(
            "T1",
            "Mean resolution time versus 24 hours",
            t1, df1, p1
        )
    )

    # T2: Independent two-sample t-test

    weekday = closed.loc[
        closed["created_at"].dt.dayofweek < 5,
        "resolution_hours"
    ].to_numpy()

    weekend = closed.loc[
        closed["created_at"].dt.dayofweek >= 5,
        "resolution_hours"
    ].to_numpy()

    n1 = len(weekday)
    n2 = len(weekend)

    standard_error = np.sqrt(
        np.var(weekday, ddof=1) / n1
        + np.var(weekend, ddof=1) / n2
    )

    t2 = (
        weekday.mean() - weekend.mean()
    ) / standard_error

    # Assignment-specific simplified degrees of freedom

    df2 = n1 + n2 - 2

    p2 = 2 * stats.t.sf(abs(t2), df2)

    results.append(
        test_result(
            "T2",
            "Weekday versus weekend resolution time",
            t2, df2, p2
        )
    )

    # T3: Paired t-test

    differences = (
        agents["hours_before"]
        - agents["hours_after"]
    ).to_numpy()

    t3, df3, p3 = one_sample_t(
        differences,
        0
    )

    results.append(
        test_result(
            "T3",
            "Agent resolution hours before versus after",
            t3, df3, p3
        )
    )

    # T4: One-way ANOVA

    metro_groups = [
        closed.loc[
            closed["city"] == city,
            "resolution_hours"
        ].to_numpy()
        for city in METRO_CITIES
    ]

    f_statistic, p4 = stats.f_oneway(
        *metro_groups
    )

    df4 = len(metro_groups) - 1

    results.append(
        test_result(
            "T4",
            "Mean resolution time across four metro cities",
            f_statistic, df4, p4
        )
    )

    # T5: Chi-square independence test

    metro = closed[
        closed["city"].isin(METRO_CITIES)
    ]

    contingency = pd.crosstab(
        metro["city"],
        metro["channel"]
    )

    chi2, p5, df5, expected = (
        stats.chi2_contingency(contingency)
    )

    results.append(
        test_result(
            "T5",
            "Independence of city and support channel",
            chi2, df5, p5
        )
    )

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "hypothesis_tests.csv",
        index=False
    )

    return report


# ==================================================
# 6. CONFIDENCE INTERVALS
# ==================================================

def run_confidence_intervals():

    results = []

    for city in METRO_CITIES:

        sample = closed.loc[
            closed["city"] == city,
            "resolution_hours"
        ].to_numpy()

        n = len(sample)

        mean = sample.mean()

        standard_error = (
            sample.std(ddof=1) / np.sqrt(n)
        )

        critical_value = stats.t.ppf(
            0.975,
            n - 1
        )

        margin = critical_value * standard_error

        results.append({
            "city": city,
            "n": n,
            "mean": round(mean, 2),
            "ci_low": round(mean - margin, 2),
            "ci_high": round(mean + margin, 2)
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "confidence_intervals.csv",
        index=False
    )

    return report


# ==================================================
# 7. TYPE I ERROR AND STATISTICAL POWER
# ==================================================

def run_error_rates():

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160)
    ]

    results = []

    for true_mean, sample_size in scenarios:

        rng = np.random.default_rng(11)

        population = (
            values - values.mean() + true_mean
        )

        critical_value = stats.t.ppf(
            0.975,
            sample_size - 1
        )

        rejected = 0

        # Complete the simulation using these steps:
        #
        # 1. Repeat 2,000 times.
        # 2. Draw sample_size values from population
        #    using rng.choice with replace=True.
        # 3. Calculate the one-sample t statistic
        #    against a null mean of 24.
        # 4. Increment rejected when the absolute
        #    statistic exceeds critical_value.

        for _ in range(2000):

            sample = rng.choice(
                population,
                size=sample_size,
                replace=True
            )

            statistic, _, _ = one_sample_t(
                sample,
                24
            )

            if abs(statistic) > critical_value:
                rejected += 1

        results.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejected / 2000
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "error_rates.csv",
        index=False
    )

    return report


# ==================================================
# MAIN PROGRAM
# ==================================================

if __name__ == "__main__":

    print("\n========== CLOSED TICKETS ==========")
    print(len(closed))

    print("\n========== DESCRIPTIVE STATISTICS ==========")
    print(run_descriptives().to_string(index=False))

    print("\n========== OUTLIERS ==========")
    print(run_outliers().to_string(index=False))

    print("\n========== SAMPLING ==========")
    print(run_sampling().to_string(index=False))

    print("\n========== CENTRAL LIMIT THEOREM ==========")
    print(json.dumps(run_clt(), indent=4))

    print("\n========== HYPOTHESIS TESTS ==========")
    print(run_hypothesis_tests().to_string(index=False))

    print("\n========== CONFIDENCE INTERVALS ==========")
    print(run_confidence_intervals().to_string(index=False))

    print("\n========== ERROR RATES ==========")
    print(run_error_rates().to_string(index=False))

    print("\nPart C statistical reports generated.")