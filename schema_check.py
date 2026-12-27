import pandas as pd

from collections import Counter


SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

def is_missing(value):
    return (
        value is None
        or str(value).strip() in ("", "NA", "null", "None")
    )

# print(is_missing(""))
# print(is_missing("NA"))
# print(is_missing(" null "))
# print(is_missing(None))
# print(is_missing("500"))
# print(is_missing("0"))

def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None

def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None

# print(safe_int("25"))
# print(safe_int("abc"))
# print(safe_int("25.5"))
# print(safe_float("599.50"))
# print(safe_float("invalid"))

def validate_record(record, schema):

    record = {
        "subscriber_id": "S0001",
        "plan_id": "P99",
        "contract": "monthly",
        "tenure_months": "80",
        "monthly_charges_inr": "-500",
        "support_calls_30d": "5",
        "autopay": "Yes"
    }

def validate_record(record, schema):
    violations = []

    for field, rules in schema.items():
        value = record.get(field)

        # Step 1: Check required values
        if is_missing(value):
            if rules.get("required", False):
                violations.append((field, "required"))

            continue

        # Step 2: Check data type
        field_type = rules.get("type")

        if field_type == "int":
            converted = safe_int(value)

        elif field_type == "float":
            converted = safe_float(value)

        else:
            converted = str(value)

        # Step 3: Check minimum value
        if "min" in rules:
            if converted < rules["min"]:
                violations.append((field, "min"))

        # Step 4: Check maximum value
        if "max" in rules:
            if converted > rules["max"]:
                violations.append((field, "max"))

        # Step 5: Check allowed values
        if "allowed" in rules:
            if converted not in rules["allowed"]:
                violations.append((field, "allowed"))

    return violations

def validate_dataset(df, stage):
    counts = Counter()
    rows_with_any_violation = 0
    records = df.to_dict("records")

    for record in df.to_dict("records"):

        violations = validate_record(record, SCHEMA)

        if violations:
            rows_with_any_violation += 1

            counts.update(violations)
    report = []
    
    for (field, rule), count in sorted(counts.items()):
        report.append({
            "stage": stage,
            "field": field,
            "rule": rule,
            "violations": count
        })

    report.append({
        "stage": stage,
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": rows_with_any_violation
    })
    return pd.DataFrame(
        report,
        columns=["stage", "field", "rule", "violations"]
    )

if __name__ == "__main__":

    valid_record = {
        "subscriber_id": "S0001",
        "plan_id": "P01",
        "contract": "month-to-month",
        "tenure_months": "24",
        "monthly_charges_inr": "599",
        "support_calls_30d": "3",
        "autopay": "Yes"
    }

    invalid_record = {
        "subscriber_id": "S0002",
        "plan_id": "P99",
        "contract": "monthly",
        "tenure_months": "80",
        "monthly_charges_inr": "-500",
        "support_calls_30d": "5",
        "autopay": "Yes"
    }

    missing_record = valid_record.copy()
    missing_record["tenure_months"] = "NA"

    print("Valid record:")
    print(validate_record(valid_record, SCHEMA))

    print("Invalid record:")
    print(validate_record(invalid_record, SCHEMA))

    print("Missing record:")
    print(validate_record(missing_record, SCHEMA))