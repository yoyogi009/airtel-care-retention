import os
import time
import json
import requests

from pathlib import Path
from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []
    page = 1
    failures = 0

    # Implement statistics collection
    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    # Implement pagination
    while True:
        stats["api_calls"] += 1

        # Implement retry handling
        try:
            response = api.get(
                page=page,
                per_page=per_page,
                headers=headers
            )

        except requests.exceptions.Timeout:
            stats["timeouts"] += 1
            failures += 1

            if failures >= 5:
                raise RuntimeError("Maximum retry limit reached")

            wait_seconds = 2 ** (failures - 1)

            stats["simulated_wait_seconds"] += wait_seconds

            sleep(wait_seconds)
            continue

        # Handle invalid requests and authentication errors
        if response.status_code in (400, 401):
            raise RuntimeError(
                f"HTTP error: {response.status_code}"
            )

        # Handle rate limiting
        if response.status_code == 429:
            stats["rate_limited_429"] += 1
            failures += 1

            if failures >= 5:
                raise RuntimeError("Maximum retry limit reached")

            retry_after = response.headers.get("Retry-After")

            if retry_after is not None:
                wait_seconds = int(retry_after)
            else:
                wait_seconds = 2 ** (failures - 1)

            stats["simulated_wait_seconds"] += wait_seconds

            sleep(wait_seconds)
            continue

        # Reject unexpected HTTP errors
        if response.status_code != 200:
            raise RuntimeError(
                f"Unexpected HTTP error: {response.status_code}"
            )

        # Reset failures after a successful request
        failures = 0

        # Collect records
        batch = response.json()

        if not batch:
            break

        rows.extend(batch)
        stats["pages_with_data"] += 1

        # Move to the next page
        page += 1

    # Implement deduplication
    seen = set()
    unique_rows = []

    for row in rows:
        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    # Update statistics
    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)

    stats["duplicates_removed"] = (
        len(rows) - len(unique_rows)
    )

    # Return rows and stats
    return unique_rows, stats

def test_auth_failure():
    bad_api = NoAuthAPI()

    try:
        fetch_all(bad_api, sleep=lambda s: None)

    except RuntimeError:
        return {
            "auth_failure_status": bad_api.last_status,
            "auth_failure_retried": bad_api.calls > 1
        }

    raise AssertionError("Expected authentication failure")

class NoAuthAPI:
    def __init__(self):
        self.api = MockTicketAPI()
        self.calls = 0
        self.last_status = None

    def get(self, page, per_page, headers=None):
        self.calls += 1

        response = self.api.get(
            page=page,
            per_page=per_page
        )

        self.last_status = response.status_code
        return response

if __name__ == "__main__":
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        sleep=lambda s: None
    )
    stats.update(test_auth_failure())
    Path("outputs").mkdir(parents=True, exist_ok=True)
    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(stats, file, indent=4)

    print(json.dumps(stats, indent=4))