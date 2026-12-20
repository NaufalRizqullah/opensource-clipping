"""Optional test credits. All writes use the caller's SQLite transaction."""

from __future__ import annotations

import hashlib
import json
import re

from .store import JobError
from .usage import validate_rates


SCHEMA = """
    CREATE TABLE IF NOT EXISTS sandbox_accounts (
        owner TEXT PRIMARY KEY, channel TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS credit_events (
        event_id TEXT PRIMARY KEY, owner TEXT NOT NULL, job_id TEXT,
        kind TEXT NOT NULL, credits INTEGER NOT NULL CHECK(credits>0), created_at REAL NOT NULL
    );
    CREATE INDEX IF NOT EXISTS account_events ON credit_events(owner);
    CREATE UNIQUE INDEX IF NOT EXISTS job_events ON credit_events(job_id, kind);
    CREATE TRIGGER IF NOT EXISTS credit_events_no_update BEFORE UPDATE ON credit_events
        BEGIN SELECT RAISE(ABORT, 'Credit events are append-only'); END;
    CREATE TRIGGER IF NOT EXISTS credit_events_no_delete BEFORE DELETE ON credit_events
        BEGIN SELECT RAISE(ABORT, 'Credit events are append-only'); END;
    CREATE TABLE IF NOT EXISTS job_usage (
        job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, key_hash TEXT NOT NULL,
        channel TEXT NOT NULL, limit_ms INTEGER NOT NULL, reserved INTEGER NOT NULL,
        rates TEXT NOT NULL, source_ms INTEGER, source_bytes INTEGER,
        status TEXT, output_bytes INTEGER NOT NULL DEFAULT 0,
        transfer_bytes INTEGER NOT NULL DEFAULT 0, stored_at REAL, removed_at REAL,
        UNIQUE(owner, key_hash)
    );
    CREATE TABLE IF NOT EXISTS attempt_usage (
        job_id TEXT NOT NULL, attempt INTEGER NOT NULL, worker_ms INTEGER, gpu_ms INTEGER,
        input_tokens INTEGER, output_tokens INTEGER, PRIMARY KEY(job_id, attempt)
    );
"""


def minutes(duration_ms):
    return (duration_ms + 59999) // 60000


def _event(db, now, event_id, owner, job_id, kind, credits):
    """Only exact replays are harmless. IDs cannot be repurposed."""
    old = db.execute("SELECT owner,job_id,kind,credits FROM credit_events WHERE event_id=?",
                     (event_id,)).fetchone()
    values = owner, job_id, kind, credits
    if old:
        if tuple(old) != values:
            raise ValueError("Conflicting sandbox credit event")
        return
    db.execute("INSERT INTO credit_events VALUES(?,?,?,?,?,?)", (event_id, *values, now))


class Sandbox:
    schema = SCHEMA

    def __init__(self, config, tokens, limits):
        if not isinstance(config, dict) or config.keys() - {"accounts", "rates", "grants"}:
            raise ValueError("Invalid sandbox configuration")
        self.accounts = config.get("accounts")
        if not isinstance(self.accounts, dict) or self.accounts.keys() != tokens.keys():
            raise ValueError("Each operator identity needs one sandbox entitlement")
        for policy in self.accounts.values():
            if (not isinstance(policy, dict) or policy.keys() != {"channel", "max_seconds"}
                    or policy["channel"] not in ("saas", "marketplace")
                    or type(policy["max_seconds"]) is not int
                    or not 0 < policy["max_seconds"] <= limits.max_seconds):
                raise ValueError("Invalid sandbox entitlement")
        self.rates = validate_rates(config.get("rates", {}))
        self.grants = config.get("grants", [])
        if not isinstance(self.grants, list):
            raise ValueError("Expected a list of sandbox grants")

    def initialize(self, db, now):
        for owner, policy in self.accounts.items():
            db.execute("INSERT OR IGNORE INTO sandbox_accounts VALUES(?,?)", (owner, policy["channel"]))
            saved = db.execute("SELECT channel FROM sandbox_accounts WHERE owner=?", (owner,)).fetchone()
            if saved[0] != policy["channel"]:
                raise ValueError("Use a distinct identity for each channel")
        for grant in self.grants:
            if not isinstance(grant, dict) or grant.keys() != {"event_id", "owner", "credits"}:
                raise ValueError("Invalid sandbox grant")
            event, owner, amount = grant["event_id"], grant["owner"], grant["credits"]
            if (not isinstance(event, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", event)
                    or not isinstance(owner, str) or self.accounts.get(owner, {}).get("channel") != "saas"
                    or type(amount) is not int or not 1 <= amount <= 1_000_000_000):
                raise ValueError("Invalid sandbox grant")
            _event(db, now, "grant:" + event, owner, None, "grant", amount)

    def balance(self, db, owner):
        policy = self.accounts[owner]
        if policy["channel"] == "marketplace":
            return {**policy, "mode": "included"}
        totals = dict(db.execute("""SELECT kind,sum(credits) FROM credit_events
                                    WHERE owner=? GROUP BY kind""", (owner,)))
        spent = totals.get("settle", 0)
        held = totals.get("reserve", 0) - totals.get("release", 0) - spent
        return {**policy, "mode": "sandbox", "available": totals.get("grant", 0) - held - spent,
                "reserved": held, "spent": spent}

    def reserve(self, db, now, owner, key, job_id, duration_ms):
        # Keep a tombstone after media deletion. A lost response must not
        # become a second debit just because the owner cleaned their history.
        digest = hashlib.sha256(key.encode()).hexdigest()
        if db.execute("SELECT 1 FROM job_usage WHERE owner=? AND key_hash=?", (owner, digest)).fetchone():
            raise JobError(410, "JOB_EXPIRED")
        account = self.balance(db, owner)
        cap = account["max_seconds"] * 1000
        if duration_ms is not None and duration_ms > cap:
            raise JobError(413, "DURATION_LIMIT")
        reserved = 0
        if account["channel"] == "saas":
            reserved = minutes(duration_ms or cap)
            if reserved > account["available"]:
                raise JobError(402, "INSUFFICIENT_CREDITS")
            _event(db, now, job_id + ":reserve", owner, job_id, "reserve", reserved)
        db.execute("""INSERT INTO job_usage(job_id,owner,key_hash,channel,limit_ms,reserved,rates,source_ms)
                      VALUES(?,?,?,?,?,?,?,?)""",
                   (job_id, owner, digest, account["channel"], cap, reserved,
                    json.dumps(self.rates), duration_ms))

    @staticmethod
    def source(db, job_id, duration_ms, size):
        row = db.execute("SELECT * FROM job_usage WHERE job_id=?", (job_id,)).fetchone()
        if not row:  # Previously accepted jobs remain outside the sandbox.
            return
        if type(duration_ms) is not int or duration_ms <= 0:
            raise JobError(422, "INVALID_VIDEO")
        if (duration_ms > row["limit_ms"] or
                (row["channel"] == "saas" and minutes(duration_ms) > row["reserved"])):
            raise JobError(413, "DURATION_LIMIT")
        db.execute("UPDATE job_usage SET source_ms=?,source_bytes=? WHERE job_id=?",
                   (duration_ms, size, job_id))

    @staticmethod
    def finish(db, now, job_id, status, output_bytes=0):
        row = db.execute("SELECT * FROM job_usage WHERE job_id=?", (job_id,)).fetchone()
        if not row or row["status"] is not None:
            return
        if row["channel"] == "saas":
            charge = minutes(row["source_ms"]) if status in ("completed", "partial") else 0
            if charge > row["reserved"]:
                raise ValueError("Cannot exceed the job reservation")
            for kind, amount in (("settle", charge), ("release", row["reserved"] - charge)):
                if amount:
                    _event(db, now, job_id + ":" + kind, row["owner"], job_id, kind, amount)
        db.execute("UPDATE job_usage SET status=?,output_bytes=?,stored_at=? WHERE job_id=?",
                   (status, output_bytes, now, job_id))
