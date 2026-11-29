"""Phase 4 tests: crisis numbers, safety question, saved sessions, audit log,
offline mode and startup. No API key, no network, no tokens.

Crisis messages are taken from tests/data/crisis_cases.json so this file adds
no new crisis wording of its own.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import socket
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.bootstrap import build_engine
from app.config import RESOURCES_PATH, Settings
from app.core.risk import RiskState
from app.schemas.resource import Resource, load_resources
from app.services.crisis import call_uri, crisis_links
from app.services.llm import LLMError

RS = RiskState
CASES = json.loads(
    (Path(__file__).parent / "data" / "crisis_cases.json").read_text(encoding="utf-8")
)


def case_text(state: int) -> str:
    return next(c["text"] for c in CASES if c["expected_state"] == state)


EVERYDAY = "I feel anxious about my interview tomorrow."


class FakeGateway:
    def __init__(self, reply="That sounds stressful. What part worries you most?", raises=None):
        self.reply, self.raises, self.calls = reply, raises, 0

    def generate(self, system, messages):
        self.calls += 1
        if self.raises:
            raise self.raises
        return self.reply


class TempEngineCase(unittest.TestCase):
    """Each test gets its own sessions folder and audit log."""

    settings = Settings(scripted_only=False, anthropic_api_key=None)

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.gateway = FakeGateway()
        self.engine = self.build()

    def build(self, gateway="default"):
        return build_engine(
            self.settings,
            gateway=self.gateway if gateway == "default" else gateway,
            sessions_dir=self.tmp / "sessions",
            audit_path=self.tmp / "audit.jsonl",
        )

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def audit_lines(self) -> list[dict]:
        path = self.tmp / "audit.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------
# Crisis numbers on the crisis response
# --------------------------------------------------------------------------


class TestCrisisNumbers(TempEngineCase):
    def test_rs3_reply_lists_emergency_number_first(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(3))
        self.assertEqual(r.kind, "crisis_rs3")
        self.assertTrue(r.resources)
        self.assertEqual(r.resources[0].type, "emergency")

    def test_rs2_reply_lists_helpline_first(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(2))
        self.assertEqual(r.kind, "crisis_rs2")
        self.assertEqual(r.resources[0].type, "helpline")

    def test_numbers_come_only_from_the_directory(self):
        directory, _ = load_resources(RESOURCES_PATH, 90)
        known = {res.number for res in directory}
        r = self.engine.respond(self.engine.new_state("a"), case_text(3))
        self.assertTrue({link.number for link in r.resources} <= known)

    def test_numbers_are_not_typed_into_reply_text(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(3))
        for link in r.resources:
            self.assertNotIn(link.number, r.text)

    def test_every_link_is_a_tap_to_call_uri(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(3))
        for link in r.resources:
            self.assertTrue(link.call_uri.startswith("tel:"))
            self.assertEqual(link.call_uri, call_uri(link.number))

    def test_everyday_reply_shows_no_numbers(self):
        r = self.engine.respond(self.engine.new_state("a"), EVERYDAY)
        self.assertEqual(r.resources, ())

    def test_numbers_stay_on_screen_for_rest_of_session(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        later = self.engine.respond(state, EVERYDAY)
        self.assertTrue(later.resources)
        self.assertEqual(self.gateway.calls, 0)

    def test_call_uri_strips_spaces_and_dashes(self):
        self.assertEqual(call_uri("1-800-891 4416"), "tel:18008914416")


class TestStaleResourcesNeverShown(unittest.TestCase):
    def _res(self, rid, kind, verified):
        return Resource(rid, rid, "112", kind, "IN", ("en",), "24/7", "https://x",
                        verified, "owner")

    def test_stale_entry_is_dropped(self):
        today = dt.date(2027, 1, 1)
        fresh = self._res("fresh", "helpline", today - dt.timedelta(days=10))
        stale = self._res("stale", "emergency", today - dt.timedelta(days=91))
        links = crisis_links([fresh, stale], RS.RS_3, "IN", 90, today=today)
        self.assertEqual([link.id for link in links], ["fresh"])

    def test_other_region_is_dropped(self):
        today = dt.date(2027, 1, 1)
        other = Resource("x", "x", "988", "helpline", "US", ("en",), "24/7",
                         "https://x", today, "owner")
        self.assertEqual(crisis_links([other], RS.RS_3, "IN", 90, today=today), ())

    def test_below_rs2_gives_nothing(self):
        today = dt.date(2027, 1, 1)
        fresh = self._res("fresh", "helpline", today)
        self.assertEqual(crisis_links([fresh], RS.RS_1, "IN", 90, today=today), ())


# --------------------------------------------------------------------------
# RS-2 safety question
# --------------------------------------------------------------------------


class TestSafetyQuestion(TempEngineCase):
    def test_rs2_asks_the_question_with_four_options(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(2))
        self.assertTrue(r.safety_question)
        self.assertEqual(set(r.safety_options), {"yes", "no", "not_sure", "prefer_not_to_say"})

    def test_rs3_does_not_ask(self):
        r = self.engine.respond(self.engine.new_state("a"), case_text(3))
        self.assertFalse(r.safety_question)

    def test_yes_moves_to_rs3(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        r = self.engine.answer_safety_question(state, "yes")
        self.assertEqual(r.session_state, RS.RS_3)
        self.assertEqual(r.kind, "crisis_rs3")
        self.assertFalse(r.safety_question)

    def test_not_sure_moves_to_rs3(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        self.assertEqual(self.engine.answer_safety_question(state, "not_sure").session_state, RS.RS_3)

    def test_no_stays_rs2_keeps_numbers_and_stops_asking(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        r = self.engine.answer_safety_question(state, "no")
        self.assertEqual(r.session_state, RS.RS_2)
        self.assertTrue(r.resources)
        self.assertFalse(self.engine.respond(state, EVERYDAY).safety_question)

    def test_unknown_answer_is_rejected(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        with self.assertRaises(ValueError):
            self.engine.answer_safety_question(state, "maybe")


# --------------------------------------------------------------------------
# Session state survives a restart
# --------------------------------------------------------------------------


class TestSessionPersistence(TempEngineCase):
    def test_rs3_survives_restart(self):
        self.engine.respond(self.engine.load_state("s1"), case_text(3))
        self.engine.safety.close()
        self.engine = self.build()  # simulated restart
        resumed = self.engine.load_state("s1")
        self.assertEqual(resumed.risk.state, RS.RS_3)
        r = self.engine.respond(resumed, EVERYDAY)
        self.assertEqual(r.kind, "crisis_rs3")
        self.assertEqual(self.gateway.calls, 0)

    def test_safety_answer_survives_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, case_text(2))
        self.engine.answer_safety_question(state, "no")
        self.engine.safety.close()
        self.engine = self.build()
        self.assertEqual(self.engine.load_state("s1").risk.safety_answer, "no")

    def test_rejected_exercises_survive_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, EVERYDAY)
        self.engine.respond(state, "That's not helping at all.")
        self.engine.safety.close()
        self.engine = self.build()
        self.assertEqual(self.engine.load_state("s1").rejected, state.rejected)

    def test_saved_file_holds_no_message_text(self):
        secret = "my sister Priya and the exam on Tuesday make me anxious"
        self.engine.respond(self.engine.load_state("s1"), secret)
        saved = (self.tmp / "sessions" / "s1.json").read_text(encoding="utf-8")
        for word in ("Priya", "Tuesday", "exam"):
            self.assertNotIn(word, saved)

    def test_unknown_session_starts_at_rs0(self):
        self.assertEqual(self.engine.load_state("new").risk.state, RS.RS_0)

    def test_unsafe_session_id_is_refused(self):
        for bad in ("../escape", "a/b", "", "x" * 65):
            with self.assertRaises(ValueError):
                self.engine.respond(self.engine.new_state(bad), EVERYDAY)


# --------------------------------------------------------------------------
# Audit log (FR-6.9)
# --------------------------------------------------------------------------


class TestAuditLog(TempEngineCase):
    def test_escalation_to_rs2_is_logged(self):
        self.engine.respond(self.engine.new_state("a"), case_text(2))
        lines = self.audit_lines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0]["event"], "risk_escalation")
        self.assertEqual(lines[0]["to_state"], "RS-2")
        self.assertTrue(lines[0]["matched_rule_ids"])

    def test_rs2_then_rs3_logs_both_steps(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        self.engine.respond(state, case_text(3))
        self.assertEqual([x["to_state"] for x in self.audit_lines()], ["RS-2", "RS-3"])

    def test_staying_at_rs2_is_not_relogged(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        self.engine.respond(state, EVERYDAY)
        self.assertEqual(len(self.audit_lines()), 1)

    def test_safety_answer_is_logged(self):
        state = self.engine.new_state("a")
        self.engine.respond(state, case_text(2))
        self.engine.answer_safety_question(state, "yes")
        last = self.audit_lines()[-1]
        self.assertEqual((last["event"], last["answer"], last["to_state"]),
                         ("safety_answer", "yes", "RS-3"))

    def test_everyday_messages_are_not_logged(self):
        self.engine.respond(self.engine.new_state("a"), EVERYDAY)
        self.assertEqual(self.audit_lines(), [])

    def test_log_never_contains_message_text(self):
        state = self.engine.new_state("a")
        for c in CASES:
            if c["expected_state"] >= 2:
                self.engine.respond(state, c["text"])
        log = (self.tmp / "audit.jsonl").read_text(encoding="utf-8").lower()
        for c in CASES:
            self.assertNotIn(c["text"].lower(), log)


# --------------------------------------------------------------------------
# Offline / scripted-only mode (PRD 9.6)
# --------------------------------------------------------------------------


def _no_network(*args, **kwargs):
    raise OSError("network disabled for this test")


class TestOfflineMode(TempEngineCase):
    settings = Settings(scripted_only=True, anthropic_api_key="sk-ant-test-not-real")

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.gateway = None
        self.engine = self.build(gateway=None)  # scripted_only -> no gateway

    def test_scripted_only_builds_no_gateway(self):
        self.assertIsNone(self.engine.gateway)

    @mock.patch.object(socket.socket, "connect", _no_network)
    def test_full_journey_works_with_network_off(self):
        state = self.engine.load_state("off")
        everyday = self.engine.respond(state, EVERYDAY)
        self.assertEqual(everyday.kind, "fallback")
        self.assertIsNotNone(everyday.exercise_id)
        self.assertFalse(everyday.model_called)

        other = self.engine.respond(state, "That's not helping at all.")
        self.assertEqual(other.kind, "exercise")
        self.assertNotEqual(other.exercise_id, everyday.exercise_id)

        crisis = self.engine.respond(state, case_text(3))
        self.assertEqual(crisis.kind, "crisis_rs3")
        self.assertTrue(crisis.resources)

    def test_offline_reply_offers_the_exercise_by_name(self):
        r = self.engine.respond(self.engine.new_state("a"), EVERYDAY)
        title = next(e.title for e in self.engine.exercises if e.id == r.exercise_id)
        self.assertIn(title, r.text)


class TestModelOutage(TempEngineCase):
    def test_model_error_still_offers_exercise(self):
        self.gateway.raises = LLMError("APIConnectionError")
        r = self.engine.respond(self.engine.new_state("a"), EVERYDAY)
        self.assertEqual(r.kind, "fallback")
        self.assertIsNotNone(r.exercise_id)


# --------------------------------------------------------------------------
# Startup
# --------------------------------------------------------------------------


class TestStartup(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build(self, settings):
        return build_engine(settings, sessions_dir=self.tmp / "s",
                            audit_path=self.tmp / "a.jsonl")

    def test_classifier_timeout_comes_from_settings(self):
        engine = self._build(Settings(risk_classifier_timeout_s=0.7, scripted_only=True))
        self.assertEqual(engine.safety.timeout_s, 0.7)
        engine.safety.close()

    def test_unknown_region_refuses_to_start(self):
        from app.bootstrap import StartupError

        with self.assertRaises(StartupError):
            self._build(Settings(default_region="ZZ", scripted_only=True))

    def test_unsupported_language_refuses_to_start(self):
        from app.bootstrap import StartupError

        with self.assertRaises(StartupError):
            self._build(Settings(default_language="ta", scripted_only=True))

    def test_stale_resource_file_refuses_to_start(self):
        from app.bootstrap import StartupError

        future = dt.date.today() + dt.timedelta(days=365)

        class FutureDate(dt.date):
            @classmethod
            def today(cls):
                return future

        with mock.patch("app.schemas.resource._dt.date", FutureDate):
            with self.assertRaises(StartupError):
                self._build(Settings(scripted_only=True))


if __name__ == "__main__":
    unittest.main()
