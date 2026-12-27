import sqlite3
import pandas as pd
from pathlib import Path


def connect_db():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    return con


def build_database():
    db_path = Path("data/care.db")

    if db_path.exists():
        db_path.unlink()

    con = connect_db()

    con.executescript(
        Path("schema.sql").read_text(encoding="utf-8")
    )

    plans = pd.read_csv("data/plans.csv")
    agents = pd.read_csv("data/agents.csv")

    subscribers = pd.read_csv(
        "data/clean/subscribers.csv",
        dtype={"phone": str}
    )

    tickets = pd.read_csv("data/clean/tickets.csv")
    usage = pd.read_csv("data/clean/monthly_usage.csv")

    subscriber_columns = [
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
        "churned"
    ]

    subscribers = subscribers[subscriber_columns].copy()

    subscribers["autopay"] = (
        subscribers["autopay"]
        .map({"Yes": 1, "No": 0})
        .astype(int)
    )

    tables = {
        "plans": plans,
        "subscribers": subscribers,
        "agents": agents,
        "tickets": tickets,
        "monthly_usage": usage
    }

    for table, df in tables.items():
        df.to_sql(
            table,
            con,
            if_exists="append",
            index=False
        )

    con.commit()
    return con


def generate_db_counts(con):
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage"
    ]

    results = []

    for table in tables:
        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        results.append({
            "table": table,
            "rows": count
        })

    df = pd.DataFrame(results)

    df.to_csv("outputs/db_counts.csv", index=False)

    return df


def insert_record(con, table, record):
    columns = ", ".join(record.keys())
    placeholders = ", ".join(["?"] * len(record))

    sql = (
        f"INSERT INTO {table} "
        f"({columns}) VALUES ({placeholders})"
    )

    con.execute(sql, tuple(record.values()))


def test_constraint(con, name, table, record):
    con.execute("SAVEPOINT constraint_test")

    try:
        insert_record(con, table, record)

        result = {
            "test": name,
            "raised": False,
            "message": "No exception"
        }

    except sqlite3.IntegrityError as exc:
        result = {
            "test": name,
            "raised": True,
            "message": str(exc)
        }

    finally:
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")

    return result


def run_constraint_tests(con):
    results = []

    base_subscriber = {
        "subscriber_id": "TEST001",
        "name": "Test Subscriber",
        "phone": "0000000001",
        "city": "Delhi",
        "plan_id": "P01",
        "contract": "month-to-month",
        "tenure_months": 12,
        "monthly_charges_inr": 299,
        "support_calls_30d": 2,
        "autopay": 1,
        "retention_offer_declined": 0,
        "churned": 0
    }

    existing_phone = con.execute(
        "SELECT phone FROM subscribers LIMIT 1"
    ).fetchone()[0]

    subscriber_tests = [
        ("fk_unknown_plan", {"plan_id": "P99"}),
        ("pk_duplicate", {"subscriber_id": "S0001"}),
        ("unique_phone", {"phone": existing_phone}),
        ("not_null_name", {"name": None})
    ]

    for test_name, changes in subscriber_tests:
        record = base_subscriber.copy()
        record.update(changes)

        results.append(
            test_constraint(
                con, test_name, "subscribers", record
            )
        )

    # TODO: Implement fk_unknown_subscriber.
    # Retrieve an existing ticket as a dictionary.
    # Change ticket_id to TEST001.
    # Change subscriber_id to S9999.
    # Pass it to test_constraint() and append the result.

        # Test foreign key: unknown subscriber
    cursor = con.execute(
        "SELECT * FROM tickets ORDER BY ticket_id LIMIT 1"
    )

    columns = [column[0] for column in cursor.description]
    ticket = dict(zip(columns, cursor.fetchone()))

    ticket["ticket_id"] = "TEST_TICKET"
    ticket["subscriber_id"] = "S9999"

    results.append(
        test_constraint(
            con,
            "fk_unknown_subscriber",
            "tickets",
            ticket
        )
    )

    # Test default column values
    record = base_subscriber.copy()
    record.pop("support_calls_30d")

    con.execute("SAVEPOINT defaults_test")

    try:
        insert_record(con, "subscribers", record)

        country, support_calls = con.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            (record["subscriber_id"],)
        ).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": (
                f"country={country};"
                f"support_calls_30d={support_calls}"
            )
        })

    except sqlite3.IntegrityError as exc:
        results.append({
            "test": "defaults",
            "raised": True,
            "message": str(exc)
        })

    finally:
        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")

    report = pd.DataFrame(
        results,
        columns=["test", "raised", "message"]
    )

    report.to_csv(
        "outputs/constraint_tests.csv",
        index=False
    )

    return report


if __name__ == "__main__":
    Path("outputs").mkdir(exist_ok=True)

    con = build_database()

    try:
        counts = generate_db_counts(con)

        print("\n========== DATABASE COUNTS ==========")
        print(counts.to_string(index=False))

        tests = run_constraint_tests(con)

        print("\n========== CONSTRAINT TESTS ==========")
        print(tests.to_string(index=False))

    finally:
        con.close()