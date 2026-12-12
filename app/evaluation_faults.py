"""Explicit faults in a separate evaluation DB; never enabled by HTTP/model data.

The lost-response experiment delays the first successful write response beyond
the app's four-second timeout. The external transaction has already committed.
The retry observes that committed operation and returns its existing ticket.
"""
import time

from app.database_config import evaluation_database


SCHEMA_SQL = """CREATE TABLE IF NOT EXISTS eval_faults (
    name text PRIMARY KEY CHECK(name IN ('lost_write_response_once','stale_vector_memory')),
    remaining integer NOT NULL DEFAULT 0 CHECK(remaining >= 0),
    triggered integer NOT NULL DEFAULT 0 CHECK(triggered >= 0),
    details jsonb NOT NULL DEFAULT '{}'::jsonb,
    armed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    triggered_at timestamptz
)"""


def initialize():
    if not evaluation_database():
        return
    from app import store
    with store.connect() as db:
        db.execute(SCHEMA_SQL)


def after_ticket_commit(result):
    if not evaluation_database() or not isinstance(result, dict) or result.get("replayed") is not False:
        return False
    ticket = result.get("ticket") or {}
    if not isinstance(ticket.get("ticket_id"), str) or not isinstance(result.get("proposal_id"), str):
        return False
    from app import store
    from psycopg.types.json import Jsonb
    details = {"proposal_id": result["proposal_id"], "ticket_id": ticket["ticket_id"],
               "mechanism": "committed_response_delayed_beyond_client_timeout", "delay_seconds": 6}
    with store.connect() as db:
        row = db.execute(
            "UPDATE eval_faults SET remaining=remaining-1,triggered=triggered+1,"
            "triggered_at=clock_timestamp(),details=details || %s "
            "WHERE name='lost_write_response_once' AND remaining>0 RETURNING name",
            (Jsonb(details),),
        ).fetchone()
    if row is None:
        return False
    # Never hold a PostgreSQL transaction or owner lock while delaying HTTP.
    time.sleep(6)
    return True
