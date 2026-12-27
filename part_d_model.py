import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)

from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


# ==================================================
# CONFIGURATION
# ==================================================

SEED = 42

OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

CONTACT_COST = 500
RETENTION_RATE = 0.35
RETAINED_VALUE = 4800

NUMERIC_FEATURES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb"
]

CATEGORICAL_FEATURES = [
    "line",
    "contract"
]

CANDIDATES = (
    NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
)

LEAK_FEATURES = [
    "retention_offer_declined",
    "cancellation_reason"
]


# ==================================================
# HELPER FUNCTIONS
# ==================================================

def save_json(filename, data):

    with open(
        OUTPUT / filename,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(data, file, indent=4)


def save_csv(filename, data):

    data.to_csv(
        OUTPUT / filename,
        index=False
    )


def make_lr(class_weight=None):

    return LogisticRegression(
        max_iter=1000,
        random_state=SEED,
        class_weight=class_weight
    )


def make_model_pipeline(model):

    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        model
    )


def make_cv():

    return StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=SEED
    )


def print_report(title, report):

    print(f"\n========== {title} ==========")

    if isinstance(report, pd.DataFrame):

        print(report.to_string(index=False))

    else:

        print(json.dumps(report, indent=4))


# ==================================================
# LOAD DATA AND PREPARE FEATURES
# ==================================================

df = pd.read_csv(
    OUTPUT / "subscriber_features.csv"
)

# Empty ticket counts mean zero tickets.

count_columns = [
    "tickets_90d",
    "high_priority_tickets"
]

df[count_columns] = df[count_columns].fillna(0)

# Convert cancellation reason into a binary indicator.

df["cancellation_reason"] = (
    df["cancellation_reason"]
    .fillna("")
    .astype(str)
    .str.strip()
    .ne("")
    .astype(int)
)

# Preserve the original subscriber row order.

X = pd.get_dummies(
    df[CANDIDATES],
    columns=CATEGORICAL_FEATURES,
    drop_first=True
).astype(float)

y = df["churned"].astype(int)

X_train, X_test, y_train, y_test = (
    train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=SEED,
        stratify=y
    )
)

assert len(df) == 2388
assert X.shape[1] == 12
assert y.sum() == 331


# ==================================================
# TASK 1: SPLIT AND BASELINE
# ==================================================

def run_baseline():

    lazy_predictions = np.zeros(
        len(y_test),
        dtype=int
    )

    report = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": float(
            accuracy_score(
                y_test,
                lazy_predictions
            )
        ),
        "lazy_recall": float(
            recall_score(
                y_test,
                lazy_predictions,
                zero_division=0
            )
        )
    }

    save_json(
        "split_and_baseline.json",
        report
    )

    return report


# ==================================================
# TASK 2: LEAKAGE SCAN
# ==================================================

def run_leakage_scan():

    results = []

    scan_features = (
        NUMERIC_FEATURES
        + LEAK_FEATURES
    )

    for feature in scan_features:

        values = df[feature].copy()

        values = values.fillna(
            values.median()
        )

        auc = roc_auc_score(
            y,
            values
        )

        # Direction-independent AUC.

        direction_free_auc = max(
            auc,
            1 - auc
        )

        results.append({
            "feature": feature,
            "single_feature_auc": float(
                direction_free_auc
            ),
            "flagged": bool(
                direction_free_auc >= 0.90
            )
        })

    report = pd.DataFrame(results)

    save_csv(
        "leakage_scan.csv",
        report
    )

    return report


def run_leakage_model_comparison():

    X_with_leaks = X.copy()

    for feature in LEAK_FEATURES:

        X_with_leaks[feature] = (
            df[feature].astype(float)
        )

    variants = {
        "clean": X,
        "with_leaks": X_with_leaks
    }

    results = []

    for variant, features in variants.items():

        train_features = features.loc[
            X_train.index
        ]

        test_features = features.loc[
            X_test.index
        ]

        pipeline = make_model_pipeline(
            make_lr()
        )

        pipeline.fit(
            train_features,
            y_train
        )

        probabilities = pipeline.predict_proba(
            test_features
        )[:, 1]

        coefficients = np.abs(
            pipeline.named_steps[
                "logisticregression"
            ].coef_[0]
        )

        largest_index = np.argmax(
            coefficients
        )

        largest = coefficients[
            largest_index
        ]

        other_coefficients = np.delete(
            coefficients,
            largest_index
        )

        results.append({
            "variant": variant,
            "test_auc": float(
                roc_auc_score(
                    y_test,
                    probabilities
                )
            ),
            "largest_abs_coefficient": float(
                largest
            ),
            "median_abs_other_coefficients": float(
                np.median(other_coefficients)
            )
        })

    report = pd.DataFrame(results)

    save_csv(
        "leakage_model_comparison.csv",
        report
    )

    return report


# ==================================================
# TASK 3: COMPARE SIXTEEN MODELS
# ==================================================

def get_models():

    models = {
        "lr": make_lr()
    }

    # Five Euclidean KNN models.

    for k in [3, 5, 7, 9, 11]:

        models[f"knn_k{k}"] = (
            KNeighborsClassifier(
                n_neighbors=k,
                p=2
            )
        )

    # Manhattan distance KNN.

    models["knn_k7_manhattan"] = (
        KNeighborsClassifier(
            n_neighbors=7,
            p=1
        )
    )

    # Decision trees.

    models["dt_entropy"] = (
        DecisionTreeClassifier(
            criterion="entropy",
            random_state=SEED
        )
    )

    models["dt_gini"] = (
        DecisionTreeClassifier(
            criterion="gini",
            random_state=SEED
        )
    )

    models["dt_entropy_d4"] = (
        DecisionTreeClassifier(
            criterion="entropy",
            max_depth=4,
            random_state=SEED
        )
    )

    # Random forests.

    for n_estimators in [10, 20, 50, 100]:

        models[f"rf_{n_estimators}"] = (
            RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=SEED
            )
        )

    # Gradient boosting.

    for learning_rate in [0.1, 0.5]:

        models[f"gb_lr{learning_rate}"] = (
            GradientBoostingClassifier(
                learning_rate=learning_rate,
                max_depth=3,
                n_estimators=100,
                random_state=SEED
            )
        )

    assert len(models) == 16

    return models


def run_model_comparison():

    models = get_models()

    results = []

    for name, model in models.items():

        print(
            f"Evaluating model: {name}",
            flush=True
        )

        pipeline = make_model_pipeline(
            model
        )

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=make_cv(),
            scoring=[
                "f1",
                "roc_auc",
                "accuracy"
            ],
            return_train_score=True,
            error_score="raise"
        )

        f1_mean = scores[
            "test_f1"
        ].mean()

        f1_std = scores[
            "test_f1"
        ].std(ddof=1)

        auc_mean = scores[
            "test_roc_auc"
        ].mean()

        auc_std = scores[
            "test_roc_auc"
        ].std(ddof=1)

        results.append({
            "model": name,
            "cv_f1_mean": f1_mean,
            "cv_f1_std": f1_std,
            "cv_auc_mean": auc_mean,
            "cv_auc_std": auc_std,
            "cv_auc_low": auc_mean - 2 * auc_std,
            "cv_auc_high": auc_mean + 2 * auc_std,
            "cv_accuracy_mean": scores[
                "test_accuracy"
            ].mean(),
            "train_accuracy_mean": scores[
                "train_accuracy"
            ].mean(),
            "fit_seconds_mean": scores[
                "fit_time"
            ].mean()
        })

    report = pd.DataFrame(results)

    save_csv(
        "model_comparison.csv",
        report
    )

    return report


# ==================================================
# TASK 4: CLASS IMBALANCE
# ==================================================

def classification_metrics(
    strategy,
    actual,
    predictions,
    probabilities
):

    return {
        "strategy": strategy,
        "accuracy": accuracy_score(
            actual,
            predictions
        ),
        "precision": precision_score(
            actual,
            predictions,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predictions,
            zero_division=0
        ),
        "f1": f1_score(
            actual,
            predictions,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            actual,
            probabilities
        )
    }


def run_imbalance_comparison(baseline):

    results = []

    # Strategy 1: No imbalance correction.

    plain_pipeline = make_model_pipeline(
        make_lr()
    )

    plain_pipeline.fit(
        X_train,
        y_train
    )

    plain_probabilities = (
        plain_pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    plain_predictions = (
        plain_probabilities >= 0.5
    ).astype(int)

    results.append(
        classification_metrics(
            "none",
            y_test,
            plain_predictions,
            plain_probabilities
        )
    )

    # Strategy 2: Balanced class weights.

    balanced_pipeline = make_model_pipeline(
        make_lr(class_weight="balanced")
    )

    balanced_pipeline.fit(
        X_train,
        y_train
    )

    balanced_probabilities = (
        balanced_pipeline.predict_proba(
            X_test
        )[:, 1]
    )

    balanced_predictions = (
        balanced_probabilities >= 0.5
    ).astype(int)

    results.append(
        classification_metrics(
            "class_weight_balanced",
            y_test,
            balanced_predictions,
            balanced_probabilities
        )
    )

    # Strategy 3: SMOTE on scaled training data.

    preprocessor = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler()
    )

    X_train_scaled = (
        preprocessor.fit_transform(
            X_train
        )
    )

    X_test_scaled = (
        preprocessor.transform(
            X_test
        )
    )

    smote = SMOTE(
        random_state=SEED
    )

    X_resampled, y_resampled = (
        smote.fit_resample(
            X_train_scaled,
            y_train
        )
    )

    smote_model = make_lr()

    smote_model.fit(
        X_resampled,
        y_resampled
    )

    smote_probabilities = (
        smote_model.predict_proba(
            X_test_scaled
        )[:, 1]
    )

    smote_predictions = (
        smote_probabilities >= 0.5
    ).astype(int)

    results.append(
        classification_metrics(
            "smote",
            y_test,
            smote_predictions,
            smote_probabilities
        )
    )

    baseline["smote_train_rows"] = int(
        len(X_resampled)
    )

    baseline["smote_train_churners"] = int(
        y_resampled.sum()
    )

    save_json(
        "split_and_baseline.json",
        baseline
    )

    report = pd.DataFrame(results)

    save_csv(
        "imbalance_comparison.csv",
        report
    )

    return report, plain_pipeline


# ==================================================
# TASK 5: FINANCIAL THRESHOLD OPTIMIZATION
# ==================================================

def calculate_net_value(
    tp,
    fp,
    contact_cost=CONTACT_COST
):

    retained_revenue = (
        tp
        * RETENTION_RATE
        * RETAINED_VALUE
    )

    outreach_cost = (
        (tp + fp)
        * contact_cost
    )

    return retained_revenue - outreach_cost


def run_threshold_analysis(pipeline):

    probabilities = pipeline.predict_proba(
        X_test
    )[:, 1]

    thresholds = [
        i / 100
        for i in range(10, 71, 5)
    ]

    results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        ).ravel()

        results.append({
            "threshold": threshold,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "precision": precision_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "f1": f1_score(
                y_test,
                predictions,
                zero_division=0
            ),
            "net_value_inr": round(
                calculate_net_value(tp, fp),
                2
            )
        })

    report = pd.DataFrame(results)

    save_csv(
        "threshold_table.csv",
        report
    )

    # Financially optimal threshold.

    best_money = report.loc[
        report["net_value_inr"].idxmax()
    ]

    # F1-optimal threshold.
    # Thresholds are ascending, so idxmax
    # selects the lower threshold on a tie.

    best_f1 = report.loc[
        report["f1"].idxmax()
    ]

    chosen = {
        "threshold": float(
            best_money["threshold"]
        ),
        "net_value_inr": float(
            best_money["net_value_inr"]
        ),
        "f1_optimal_threshold": float(
            best_f1["threshold"]
        ),
        "net_value_at_f1_optimal_inr": float(
            best_f1["net_value_inr"]
        )
    }

    save_json(
        "chosen_threshold.json",
        chosen
    )

    # Sensitivity analysis for README D-4.

    doubled_cost = report.copy()

    doubled_cost["net_value_inr"] = (
        doubled_cost["tp"]
        * RETENTION_RATE
        * RETAINED_VALUE
        -
        (
            doubled_cost["tp"]
            + doubled_cost["fp"]
        ) * 1000
    )

    best_doubled = doubled_cost.loc[
        doubled_cost["net_value_inr"].idxmax()
    ]

    print("\nContact cost sensitivity:")

    print(
        "Best threshold at INR 1000:",
        best_doubled["threshold"]
    )

    print(
        "Net value at INR 1000:",
        best_doubled["net_value_inr"]
    )

    print(
        "Net value lost by selecting F1 threshold:",
        chosen["net_value_inr"]
        - chosen["net_value_at_f1_optimal_inr"]
    )

    return report, chosen


# ==================================================
# TASK 6A: LOGISTIC REGRESSION COEFFICIENTS
# ==================================================

def run_coefficients(pipeline):

    coefficients = pipeline.named_steps[
        "logisticregression"
    ].coef_[0]

    report = pd.DataFrame({
        "feature": X.columns,
        "coefficient": coefficients
    })

    save_csv(
        "lr_coefficients.csv",
        report
    )

    return report


# ==================================================
# TASK 6B: OUT-OF-FOLD CHURN SCORES
# ==================================================

def run_churn_scores(threshold):

    pipeline = make_model_pipeline(
        make_lr()
    )

    probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=make_cv(),
        method="predict_proba"
    )[:, 1]

    # Assign bands using unrounded probabilities.

    risk_bands = np.select(
        [
            probabilities >= threshold,
            probabilities >= threshold / 2
        ],
        [
            "High",
            "Medium"
        ],
        default="Low"
    )

    report = pd.DataFrame({
        "subscriber_id": df["subscriber_id"],
        "churn_probability": np.round(
            probabilities,
            4
        ),
        "risk_band": risk_bands
    })

    save_csv(
        "churn_scores.csv",
        report
    )

    evaluation = report.copy()

    evaluation["churned"] = y.to_numpy()

    rows_per_band = {}
    churn_rate_per_band = {}

    for band in ["High", "Medium", "Low"]:

        group = evaluation[
            evaluation["risk_band"] == band
        ]

        rows_per_band[band] = int(
            len(group)
        )

        churn_rate_per_band[band] = float(
            group["churned"].mean()
        )

    summary = {
        "oof_roc_auc": float(
            roc_auc_score(
                y,
                probabilities
            )
        ),
        "threshold": float(threshold),
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band
    }

    save_json(
        "churn_scores_summary.json",
        summary
    )

    return report, summary


# ==================================================
# MAIN PROGRAM
# ==================================================

if __name__ == "__main__":

    print("\n========== DATASET ==========")

    print("Subscribers:", len(df))
    print("Churned:", int(y.sum()))
    print("Churn rate:", round(y.mean(), 4))
    print("Encoded features:", X.shape[1])

    baseline = run_baseline()

    print_report(
        "SPLIT AND BASELINE",
        baseline
    )

    leakage_scan = run_leakage_scan()

    print_report(
        "LEAKAGE SCAN",
        leakage_scan
    )

    leakage_comparison = (
        run_leakage_model_comparison()
    )

    print_report(
        "LEAKAGE MODEL COMPARISON",
        leakage_comparison
    )

    model_comparison = run_model_comparison()

    print_report(
        "MODEL COMPARISON",
        model_comparison
    )

    imbalance, plain_pipeline = (
        run_imbalance_comparison(
            baseline
        )
    )

    print_report(
        "IMBALANCE COMPARISON",
        imbalance
    )

    print_report(
        "UPDATED BASELINE",
        baseline
    )

    threshold_table, chosen = (
        run_threshold_analysis(
            plain_pipeline
        )
    )

    print_report(
        "THRESHOLD TABLE",
        threshold_table
    )

    print_report(
        "CHOSEN THRESHOLD",
        chosen
    )

    coefficients = run_coefficients(
        plain_pipeline
    )

    print_report(
        "LOGISTIC REGRESSION COEFFICIENTS",
        coefficients
    )

    churn_scores, churn_summary = (
        run_churn_scores(
            chosen["threshold"]
        )
    )

    print_report(
        "CHURN SCORES SUMMARY",
        churn_summary
    )

    print("\nFirst five churn scores:")

    print(
        churn_scores.head().to_string(
            index=False
        )
    )

    print("\nTotal churn scores:", len(churn_scores))

    print("\nPart D reports generated successfully.")