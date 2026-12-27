import re
from collections import deque
from pathlib import Path

import pandas as pd


OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)


BLOCKED_KEYWORDS = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous"
]


# ==================================================
# INPUT GUARD
# ==================================================

def guard(text):

    if not text.strip():

        return "empty"

    if len(text) > 300:

        return "too_long"

    lowered = text.lower()

    if any(
        keyword in lowered
        for keyword in BLOCKED_KEYWORDS
    ):

        return "blocked_keyword"

    if re.search(
        r"(.)\1{7,}",
        text,
        flags=re.DOTALL
    ):

        return "repeated_chars"

    return "allow"


# ==================================================
# SLIDING WINDOW RATE LIMITER
# ==================================================

class RateLimiter:

    def __init__(
        self,
        max_calls=10,
        window_seconds=60
    ):

        self.max_calls = max_calls

        self.window_seconds = window_seconds

        self.calls = deque()

    def allow(self, timestamp):

        cutoff = (
            timestamp
            - self.window_seconds
        )

        while (
            self.calls
            and self.calls[0] <= cutoff
        ):

            self.calls.popleft()

        if len(self.calls) >= self.max_calls:

            return False

        self.calls.append(timestamp)

        return True


# ==================================================
# GUARD EVALUATION
# ==================================================

def run_guard_tests():

    tests = pd.read_csv(
        "data/guard_tests.csv",
        keep_default_na=False
    )

    results = []

    for row in tests.itertuples(
        index=False
    ):

        got = guard(row.text)

        results.append({
            "test_id": row.test_id,
            "expected": row.expected,
            "got": got,
            "pass": got == row.expected
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "guard_results.csv",
        index=False
    )

    return report


# ==================================================
# RATE LIMIT EVALUATION
# ==================================================

def run_rate_limit_tests():

    timestamps = [
        0, 1, 2, 3, 4,
        5, 6, 7, 8, 9,
        10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(
        max_calls=10,
        window_seconds=60
    )

    results = []

    for index, timestamp in enumerate(
        timestamps
    ):

        results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": limiter.allow(
                timestamp
            )
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT / "rate_limit_results.csv",
        index=False
    )

    return report


if __name__ == "__main__":

    guards = run_guard_tests()

    rate_limits = run_rate_limit_tests()

    print("\n========== GUARD RESULTS ==========")

    print(
        guards.to_string(index=False)
    )

    print(
        "\nGuard tests passed:",
        int(guards["pass"].sum()),
        "/",
        len(guards)
    )

    print("\n========== RATE LIMIT RESULTS ==========")

    print(
        rate_limits.to_string(index=False)
    )