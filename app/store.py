"""Эту БД предметной области открывает только сервис domain."""
import json
import sys

import psycopg
from psycopg.types.json import Jsonb

from app.database_config import database_name


def connect():
    return psycopg.connect(host="db", user="student", dbname=database_name(), connect_timeout=3)


def initialize():
    with connect() as db:
        db.execute("CREATE EXTENSION IF NOT EXISTS vector")
        db.execute("""
            CREATE TABLE IF NOT EXISTS domain_state (
                kind text NOT NULL, id text NOT NULL, body jsonb NOT NULL,
                PRIMARY KEY (kind, id)
            )
        """)


def seed():
    data = json.load(sys.stdin)
    keys = {"identities": ["user_id"], "accounts": ["tenant_id"],
            "service_statuses": ["service_id", "region"], "tickets": ["ticket_id"]}
    with connect() as db:
        for kind, fields in keys.items():
            for record in data[kind]:
                key = "/".join(record[field] for field in fields)
                db.execute(
                    "INSERT INTO domain_state VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                    (kind, key, Jsonb(record)),
                )
        print(db.execute("SELECT kind,count(*) FROM domain_state GROUP BY kind ORDER BY kind").fetchall())


def find(kind, key):
    with connect() as db:
        row = db.execute("SELECT body FROM domain_state WHERE kind=%s AND id=%s",
                         (kind, key)).fetchone()
        return row[0] if row else None


if __name__ == "__main__":
    initialize()
    seed()
