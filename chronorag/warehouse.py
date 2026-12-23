"""Snowflake access. Without an account it runs the same SQL on fakesnow, a local emulator."""

import os
from pathlib import Path

import pandas as pd
import snowflake.connector
from snowflake.connector.pandas_tools import write_pandas

SQL = Path(__file__).parent.parent / "sql"
_emulator = None


def is_real() -> bool:
    return bool(os.getenv("SNOWFLAKE_ACCOUNT") and os.getenv("SNOWFLAKE_TOKEN"))


def connect():
    if is_real():
        return snowflake.connector.connect(
            account=os.environ["SNOWFLAKE_ACCOUNT"],
            user=os.getenv("SNOWFLAKE_USER", "CHRONORAG_BOT"),
            authenticator="PROGRAMMATIC_ACCESS_TOKEN",
            token=os.environ["SNOWFLAKE_TOKEN"],
            role=os.getenv("SNOWFLAKE_ROLE", "CHRONORAG_ROLE"),
            warehouse=os.getenv("SNOWFLAKE_WAREHOUSE", "CHRONORAG_WH"),
            database=os.getenv("SNOWFLAKE_DATABASE", "CHRONORAG"),
            schema="PUBLIC",
        )
    global _emulator
    if _emulator is None:
        import fakesnow

        _emulator = fakesnow.patch(extra_targets=[f"{__name__}.write_pandas"])
        _emulator.__enter__()
    return snowflake.connector.connect(user="local", password="local", account="local", database="CHRONORAG",
                                       schema="PUBLIC")


def run_file(conn, name: str) -> None:
    text = "\n".join(line.split("--")[0] for line in (SQL / name).read_text(encoding="utf-8").splitlines())
    for statement in filter(str.strip, text.split(";")):
        conn.cursor().execute(statement)


def query(conn, sql: str, params: tuple = ()) -> pd.DataFrame:
    cursor = conn.cursor().execute(sql, params)
    return pd.DataFrame(cursor.fetchall(), columns=[c[0].lower() for c in cursor.description])


def append(conn, schema: str, table: str, rows: pd.DataFrame) -> None:
    rows = rows.rename(columns=str.upper).reset_index(drop=True)
    write_pandas(conn, rows, table.upper(), schema=schema.upper(), quote_identifiers=False, use_logical_type=True)


def load_raw(conn, csv: Path) -> None:
    """Refill the raw table. Safe to repeat: the old rows are replaced in one transaction."""
    rows = pd.read_csv(csv, parse_dates=["ts_utc"])
    rows["ts_utc"] = rows["ts_utc"].dt.tz_localize(None)
    run_file(conn, "01_tables.sql")
    conn.cursor().execute("delete from raw.hourly")
    append(conn, "raw", "hourly", rows)
    run_file(conn, "02_hours.sql")
    run_file(conn, "03_scores.sql")
