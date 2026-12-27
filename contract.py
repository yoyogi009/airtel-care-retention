import json


CONTRACT = {
    "reasoning": {
        "type": "string",
        "description": "One sentence"
    },
    "customer_name": {
        "type": "string",
        "nullable": True
    },
    "product": {
        "type": "string",
        "nullable": True
    },
    "issue_type": {
        "type": "string",
        "allowed": [
            "billing",
            "technical",
            "cancellation",
            "other"
        ]
    },
    "urgency": {
        "type": "string",
        "allowed": [
            "urgent",
            "normal",
            "low"
        ]
    },
    "refund_requested": {
        "type": "boolean"
    },
    "amount_inr": {
        "type": "number",
        "nullable": True
    }
}


def clean_for_prompt(text):

    return " ".join(
        text.replace("!", "").split()
    )


def build_prompt(text, feedback=""):

    parts = [
        "Write only valid JSON following this contract",
        json.dumps(CONTRACT)
    ]

    if feedback:

        parts.append(feedback)

    parts.append(
        f"MESSAGE: {text}"
    )

    return "\n".join(parts)


def reject_constant(value):

    raise ValueError(
        f"Invalid JSON constant: {value}"
    )


def parse(raw):

    result = json.loads(
        raw,
        parse_constant=reject_constant
    )

    if not isinstance(result, dict):

        raise ValueError(
            "Response must be a JSON object"
        )

    return result


def check(result):

    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:

            problems.append(
                f"Missing key: {key}"
            )

            continue

        value = result[key]

        if value is None:

            if not rule.get("nullable", False):

                problems.append(
                    f"{key} cannot be null"
                )

            continue

        expected_type = rule["type"]

        if expected_type == "string":

            valid_type = isinstance(
                value,
                str
            )

        elif expected_type == "boolean":

            valid_type = isinstance(
                value,
                bool
            )

        elif expected_type == "number":

            valid_type = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
            )

        else:

            valid_type = False

        if not valid_type:

            problems.append(
                f"{key} must be {expected_type}"
            )

            continue

        if "allowed" in rule:

            if value not in rule["allowed"]:

                problems.append(
                    f"{key} must be one of "
                    f"{rule['allowed']}"
                )

    return problems