"""Sleep and daily-habit records: one row per person per day, never any message text.

`date` is the day the person woke up. The person is a random id kept in their browser.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

CLOCK = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"
DAY_STARTS = 4  # before 4 a.m. "today" still means the day that is ending


class Habits(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    bed_time: str | None = Field(default=None, pattern=CLOCK)
    wake_time: str | None = Field(default=None, pattern=CLOCK)
    sleep_minutes: int | None = Field(default=None, ge=0, le=1440)
    awakenings: int | None = Field(default=None, ge=0, le=20)
    sleep_quality: int | None = Field(default=None, ge=1, le=5)
    nap_minutes: int | None = Field(default=None, ge=0, le=720)
    caffeine_cups: int | None = Field(default=None, ge=0, le=20)
    last_caffeine_time: str | None = Field(default=None, pattern=CLOCK)
    exercise_minutes: int | None = Field(default=None, ge=0, le=600)
    screen_in_bed: bool | None = None


def valid_fields(raw: dict) -> dict:
    """The fields that pass their checks; one bad value does not lose the others."""
    out = {}
    for name, value in raw.items():
        try:
            if value is not None:
                out[name] = getattr(Habits(**{name: value}), name)
        except ValidationError:
            continue
    return out


def date_for(day: str, now: dt.datetime) -> str | None:
    """The record a message is about. Habits ("usual") and unclear days are never saved."""
    today = (now - dt.timedelta(hours=DAY_STARTS)).date()
    back = {"last_night": 0, "today": 0, "yesterday": 1}.get(day)
    return None if back is None else (today - dt.timedelta(days=back)).isoformat()


def slept(fields: dict) -> int | None:
    """Minutes asleep: what they said, else worked out from the two times."""
    if "sleep_minutes" in fields:
        return fields["sleep_minutes"]
    if "bed_time" in fields and "wake_time" in fields:
        bed, wake = (int(t[:2]) * 60 + int(t[3:]) for t in (fields["bed_time"], fields["wake_time"]))
        return (wake - bed) % 1440
    return None


class Tracker:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._db()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS days (person TEXT, date TEXT, fields TEXT, PRIMARY KEY (person, date))")

    def _db(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5)

    def get(self, person: str, date: str) -> dict:
        with closing(self._db()) as db:
            row = db.execute("SELECT fields FROM days WHERE person = ? AND date = ?", (person, date)).fetchone()
        return json.loads(row[0]) if row else {}

    def put(self, person: str, date: str, fields: dict) -> None:
        """Replace the day. No fields: the day is removed."""
        with closing(self._db()) as db, db:
            if fields:
                db.execute("INSERT OR REPLACE INTO days VALUES (?, ?, ?)", (person, date, json.dumps(fields)))
            else:
                db.execute("DELETE FROM days WHERE person = ? AND date = ?", (person, date))

    def add(self, person: str, date: str, fields: dict) -> tuple[dict, dict]:
        """Save what is new. Returns (saved, conflicts); a saved value is never replaced here."""
        old = self.get(person, date)
        conflicts = {k: v for k, v in fields.items() if k in old and old[k] != v}
        new = {k: v for k, v in fields.items() if k not in old}
        if new:
            self.put(person, date, {**old, **new})
        return new, conflicts

    def recent(self, person: str, limit: int = 400) -> list[dict]:
        with closing(self._db()) as db:
            rows = db.execute("SELECT date, fields FROM days WHERE person = ? ORDER BY date DESC LIMIT ?",
                              (person, limit)).fetchall()
        return [{"date": d, "fields": json.loads(f), "slept": slept(json.loads(f))} for d, f in rows]

    def delete(self, person: str) -> None:
        with closing(self._db()) as db, db:
            db.execute("DELETE FROM days WHERE person = ?", (person,))
