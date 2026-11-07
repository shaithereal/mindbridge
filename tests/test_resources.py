"""Phase 1 tests: resource directory (FR-6.4).

Run with: python3 -m unittest discover -s tests -t . -v
(from the mindbridge/ project root)
"""

from __future__ import annotations

import datetime as dt
import unittest

from app.config import settings, RESOURCES_PATH
from app.schemas.resource import Resource, load_resources


class TestResourceFileSchema(unittest.TestCase):
    """Structural checks against the real data/resources.json file.

    Freshness is NOT enforced here (enforce_freshness=False) because
    Phase 1 is schema validation; freshness is covered separately below
    with a dedicated, deterministic test.
    """

    @classmethod
    def setUpClass(cls):
        cls.resources, cls.problems = load_resources(
            RESOURCES_PATH,
            max_age_days=settings.resource_max_age_days,
            enforce_freshness=False,
        )

    def test_file_parses_as_list(self):
        self.assertIsInstance(self.resources, list)

    def test_no_schema_problems(self):
        self.assertEqual(
            self.problems, [], f"Schema problems found: {self.problems}"
        )

    def test_at_least_two_resources(self):
        # FR-6.4 doesn't set a minimum count, but an empty directory
        # would make FR-6.3 (crisis screen must list numbers) impossible.
        self.assertGreaterEqual(len(self.resources), 2)

    def test_every_resource_has_valid_type(self):
        for r in self.resources:
            self.assertIn(r.type, {"helpline", "text", "emergency", "hospital"})

    def test_ids_are_unique(self):
        ids = [r.id for r in self.resources]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate resource ids found")

    def test_no_prohibited_connection_claims(self):
        # Belt-and-suspenders: load_resources already checks this, but
        # assert it explicitly here since it's a hard safety requirement
        # (Section 6.2) rather than an incidental schema detail.
        for r in self.resources:
            problems = r.validate(max_age_days=10**9)
            claim_problems = [p for p in problems if "connection claim" in p]
            self.assertEqual(claim_problems, [], claim_problems)


class TestResourceFreshnessGate(unittest.TestCase):
    """Deterministic tests of the freshness gate itself (FR-6.4), using
    synthetic dates rather than depending on "today" against the real
    data file (which will itself age out in 90 days by design)."""

    def _make(self, last_verified: dt.date) -> Resource:
        return Resource(
            id="test-entry",
            name="Test Helpline",
            number="000",
            type="helpline",
            region="IN",
            languages=("en",),
            hours="24/7",
            source_url="https://example.org",
            last_verified=last_verified,
            verified_by="Test Owner",
        )

    def test_fresh_entry_passes(self):
        fresh = self._make(dt.date.today() - dt.timedelta(days=10))
        problems = fresh.validate(max_age_days=90)
        self.assertEqual(problems, [])

    def test_stale_entry_fails(self):
        stale = self._make(dt.date.today() - dt.timedelta(days=200))
        problems = stale.validate(max_age_days=90)
        self.assertTrue(
            any("exceeds the 90-day freshness gate" in p for p in problems)
        )

    def test_boundary_at_exactly_max_age_passes(self):
        boundary = self._make(dt.date.today() - dt.timedelta(days=90))
        problems = boundary.validate(max_age_days=90)
        self.assertEqual(problems, [])

    def test_real_file_passes_freshness_gate_today(self):
        # This will start failing roughly 90 days after the data was
        # last (re)verified -- that is the gate working as intended,
        # not a bug. See Section 3 / FR-6.4.
        _, problems = load_resources(
            RESOURCES_PATH,
            max_age_days=settings.resource_max_age_days,
            enforce_freshness=True,
        )
        stale = [p for p in problems if "freshness gate" in p]
        self.assertEqual(
            stale,
            [],
            "One or more resource entries are stale -- re-verify and "
            "update last_verified (PRD Section 3): " + str(stale),
        )


class TestResourceSchemaRejectsBadData(unittest.TestCase):
    """Negative tests: confirm the validator actually catches problems,
    not just that the current (good) data file happens to pass."""

    def test_missing_field_is_caught(self):
        from app.schemas.resource import _resource_from_dict

        bad = {
            "id": "bad-1",
            "name": "Missing stuff",
            # no "number"
            "type": "helpline",
            "region": "IN",
            "languages": ["en"],
            "hours": "24/7",
            "source_url": "https://example.org",
            "last_verified": "2026-01-01",
            "verified_by": "Someone",
        }
        res, problems = _resource_from_dict(bad)
        self.assertIsNone(res)
        self.assertTrue(problems)

    def test_invalid_type_is_caught(self):
        r = Resource(
            id="bad-2",
            name="Bad type",
            number="123",
            type="not-a-real-type",
            region="IN",
            languages=("en",),
            hours="24/7",
            source_url="https://example.org",
            last_verified=dt.date.today(),
            verified_by="Someone",
        )
        problems = r.validate(max_age_days=90)
        self.assertTrue(any("not in" in p for p in problems))

    def test_prohibited_connection_claim_is_caught(self):
        r = Resource(
            id="bad-3",
            name="Help is on the way helpline",
            number="123",
            type="helpline",
            region="IN",
            languages=("en",),
            hours="24/7",
            source_url="https://example.org",
            last_verified=dt.date.today(),
            verified_by="Someone",
        )
        problems = r.validate(max_age_days=90)
        self.assertTrue(any("prohibited connection claim" in p for p in problems))


if __name__ == "__main__":
    unittest.main()
