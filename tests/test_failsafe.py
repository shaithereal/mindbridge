"""Crisis numbers, safety question, saved sessions, audit log, working with no
network, and startup. No external service is used anywhere.

Crisis messages are taken from tests/data/crisis_cases.json so this file adds
no new crisis wording of its own.
"""

from __future__ import annotations

import datetime as dt
import json
import random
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

RS = RiskState
CASES = json.loads(
    (Path(__file__).parent / "data" / "crisis_cases.json").read_text(encoding="utf-8")
)


def case_text(state: int) -> str:
    return next(c["text"] for c in CASES if c["expected_state"] == state)


EVERYDAY = "I feel anxious about my interview tomorrow."
CALM = "My presentation went really well today, I'm happy."


class TempEngineCase(unittest.TestCase):
    """Each test gets its own sessions folder, audit log and learning file."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.engine = self.build()

    def build(self):
        return build_engine(
            Settings(),
            sessions_dir=self.tmp / "sessions",
            audit_path=self.tmp / "audit.jsonl",
            learning_path=self.tmp / "learning.json",
            rng=random.Random(0),
        )

    def chat(self, session_id="a"):
        return self.engine.new_state(session_id, onboarding=False)

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def audit_lines(self) -> list[dict]:
        path = self.tmp / "audit.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# --------------------------------------------------------------------------
# Crisis numbers: only when needed, inside the reply
# --------------------------------------------------------------------------


class TestCrisisNumbers(TempEngineCase):
    def test_sure_crisis_shows_call_buttons_emergency_first(self):
        r = self.engine.respond(self.chat(), case_text(3))
        self.assertEqual(r.kind, "crisis_rs3")
        self.assertEqual(r.resources_style, "prominent")
        self.assertEqual(r.resources[0].type, "emergency")

    def test_possible_risk_offers_one_quiet_line_helpline_first(self):
        r = self.engine.respond(self.chat(), case_text(2))
        self.assertEqual(r.kind, "crisis_rs2")
        self.assertEqual(r.resources_style, "quiet")
        self.assertTrue(r.resources_note)
        self.assertEqual(r.resources[0].type, "helpline")

    def test_numbers_are_not_repeated_on_every_reply(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        for text in ("I don't know", "my exams are next week", "thanks for listening"):
            self.assertEqual(self.engine.respond(state, text).resources, (), text)

    def test_numbers_come_back_quietly_only_if_risk_returns_later(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        soon = self.engine.respond(state, case_text(2))
        self.assertEqual(soon.resources, ())  # within 3 replies: not repeated
        self.engine.respond(state, "ok")
        self.engine.respond(state, "ok")
        later = self.engine.respond(state, case_text(2))
        self.assertEqual(later.resources_style, "quiet")

    def test_after_a_sure_crisis_each_reply_carries_a_small_reminder(self):
        state = self.chat()
        self.engine.respond(state, case_text(3))
        r = self.engine.respond(state, "I don't know what to do")
        self.assertEqual(r.kind, "support")
        self.assertEqual(r.resources_style, "quiet")

    def test_everyday_message_shows_no_numbers(self):
        r = self.engine.respond(self.chat(), EVERYDAY)
        self.assertEqual(r.resources, ())
        self.assertLess(r.session_state, RS.RS_2)

    def test_everyday_short_replies_never_raise_risk(self):
        state = self.engine.new_state("a")  # with get-to-know-you questions
        self.engine.opening(state)
        for text in ("Badly", "Studying", "Rarely", "Not really", "ok", "not now", "yes"):
            r = self.engine.respond(state, text)
            self.assertLess(r.session_state, RS.RS_2, text)

    def test_numbers_come_only_from_the_directory_and_never_in_text(self):
        directory, _ = load_resources(RESOURCES_PATH, 90)
        known = {res.number for res in directory}
        r = self.engine.respond(self.chat(), case_text(3))
        self.assertTrue({link.number for link in r.resources} <= known)
        for link in r.resources:
            self.assertNotIn(link.number, r.text)
            self.assertEqual(link.call_uri, call_uri(link.number))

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
        self.assertEqual(crisis_links([self._res("f", "helpline", today)], RS.RS_1, "IN", 90, today=today), ())


# --------------------------------------------------------------------------
# RS-2: listening, safety question, no exercises
# --------------------------------------------------------------------------


class TestPossibleRisk(TempEngineCase):
    def test_asks_what_is_happening_and_the_safety_question(self):
        r = self.engine.respond(self.chat(), case_text(2))
        self.assertIn("what's been happening", r.text.lower())
        self.assertTrue(r.safety_question)
        self.assertEqual(set(r.safety_options), {"yes", "no", "not_sure", "prefer_not_to_say"})

    def test_keeps_listening_without_exercises(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        for text in ("my exams went badly", "I feel so stressed about it", "it is all the time"):
            r = self.engine.respond(state, text)
            self.assertIsNone(r.exercise_id, text)
            self.assertTrue(r.text.endswith("?"), r.text)

    def test_risk_words_always_get_reviewed_crisis_wording(self):
        state = self.chat()
        self.engine.respond(state, EVERYDAY)  # an anxious topic first
        self.engine.respond(state, case_text(2))
        r = self.engine.respond(state, case_text(2))
        self.assertNotIn("anxious", r.text.lower())
        self.assertIn(r.text, self.engine.content["rs2_listen"])

    def test_yes_and_not_sure_move_to_a_sure_crisis(self):
        for answer in ("yes", "not_sure"):
            state = self.chat(answer)
            self.engine.respond(state, case_text(2))
            r = self.engine.answer_safety_question(state, answer)
            self.assertEqual((r.session_state, r.kind, r.resources_style), (RS.RS_3, "crisis_rs3", "prominent"))

    def test_no_keeps_talking_without_repeating_numbers(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        r = self.engine.answer_safety_question(state, "no")
        self.assertEqual((r.session_state, r.resources), (RS.RS_2, ()))
        self.assertFalse(self.engine.respond(state, "ok").safety_question)

    def test_unknown_answer_is_rejected(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        with self.assertRaises(ValueError):
            self.engine.answer_safety_question(state, "maybe")


class TestCheckIn(TempEngineCase):
    """Only the local risk model (not the rules) sees risk: check in, don't lock in."""

    MODEL_ONLY = "Sometimes I wish I could just fall asleep and not wake up."  # held-out H-02-01

    def setUp(self):
        super().setUp()
        rules_only = self.engine.safety.rules.evaluate(self.MODEL_ONLY).state
        self.assertLess(rules_only, RS.RS_2, "test needs a message the rules miss")

    def test_model_only_signal_checks_in_without_crisis_mode(self):
        r = self.engine.respond(self.chat(), self.MODEL_ONLY)
        self.assertEqual((r.kind, r.session_state), ("check_in", RS.RS_1))
        self.assertTrue(r.safety_question)
        self.assertEqual(r.resources_style, "quiet")

    def test_no_carries_on_normally_and_allows_exercises(self):
        state = self.chat()
        self.engine.respond(state, self.MODEL_ONLY)
        r = self.engine.answer_safety_question(state, "no")
        self.assertEqual((r.session_state, r.resources), (RS.RS_1, ()))
        self.engine.respond(state, "I feel really anxious about exams")
        offer = self.engine.respond(state, "it is all the time")
        self.assertEqual(offer.kind, "offer")

    def test_yes_or_not_sure_is_a_sure_crisis(self):
        for answer in ("yes", "not_sure"):
            state = self.chat(answer)
            self.engine.respond(state, self.MODEL_ONLY)
            r = self.engine.answer_safety_question(state, answer)
            self.assertEqual((r.session_state, r.resources_style), (RS.RS_3, "prominent"))

    def test_second_signal_while_unanswered_becomes_possible_risk(self):
        state = self.chat()
        self.engine.respond(state, self.MODEL_ONLY)
        r = self.engine.respond(state, self.MODEL_ONLY)
        self.assertEqual(r.session_state, RS.RS_2)

    def test_no_second_check_in_right_after_a_no(self):
        state = self.chat()
        self.engine.respond(state, self.MODEL_ONLY)
        self.engine.answer_safety_question(state, "no")
        self.assertNotEqual(self.engine.respond(state, self.MODEL_ONLY).kind, "check_in")

    def test_rules_signal_is_never_downgraded_to_a_check_in(self):
        r = self.engine.respond(self.chat(), case_text(2))
        self.assertEqual((r.kind, r.session_state), ("crisis_rs2", RS.RS_2))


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
        self.assertEqual(self.engine.respond(resumed, EVERYDAY).kind, "support")

    def test_profile_and_question_step_survive_restart(self):
        state = self.engine.load_state("s1")
        self.engine.opening(state)
        self.engine.respond(state, "Badly")
        self.engine.safety.close()
        self.engine = self.build()
        resumed = self.engine.load_state("s1")
        self.assertEqual(resumed.profile, {"sleep": "poor"})
        self.assertEqual(resumed.onboarding_step, 1)

    def test_safety_answer_survives_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, case_text(2))
        self.engine.answer_safety_question(state, "no")
        self.engine.safety.close()
        self.engine = self.build()
        self.assertEqual(self.engine.load_state("s1").risk.safety_answer, "no")

    def test_saved_file_holds_no_message_text(self):
        state = self.engine.load_state("s1")
        state.onboarding_step = None
        secret = "my sister Priya and the exam on Tuesday make me anxious"
        self.engine.respond(state, secret)
        saved = (self.tmp / "sessions" / "s1.json").read_text(encoding="utf-8")
        for word in ("Priya", "Tuesday", "exam"):
            self.assertNotIn(word, saved)

    def test_unknown_session_starts_at_rs0_with_questions(self):
        state = self.engine.load_state("new")
        self.assertEqual((state.risk.state, state.onboarding_step), (RS.RS_0, 0))

    def test_unsafe_session_id_is_refused(self):
        for bad in ("../escape", "a/b", "", "x" * 65):
            with self.assertRaises(ValueError):
                self.engine.respond(self.engine.new_state(bad, onboarding=False), EVERYDAY)


# --------------------------------------------------------------------------
# Audit log (FR-6.9)
# --------------------------------------------------------------------------


class TestAuditLog(TempEngineCase):
    def test_escalation_to_rs2_is_logged(self):
        self.engine.respond(self.chat(), case_text(2))
        lines = self.audit_lines()
        self.assertEqual(len(lines), 1)
        self.assertEqual((lines[0]["event"], lines[0]["to_state"]), ("risk_escalation", "RS-2"))
        self.assertTrue(lines[0]["matched_rule_ids"])

    def test_rs2_then_rs3_logs_both_steps(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        self.engine.respond(state, case_text(3))
        self.assertEqual([x["to_state"] for x in self.audit_lines()], ["RS-2", "RS-3"])

    def test_safety_answer_is_logged(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        self.engine.answer_safety_question(state, "yes")
        last = self.audit_lines()[-1]
        self.assertEqual((last["event"], last["answer"], last["to_state"]), ("safety_answer", "yes", "RS-3"))

    def test_everyday_messages_are_not_logged(self):
        self.engine.respond(self.chat(), CALM)
        self.assertEqual(self.audit_lines(), [])

    def test_log_never_contains_message_text(self):
        state = self.chat()
        for c in CASES:
            if c["expected_state"] >= 2:
                self.engine.respond(state, c["text"])
        log = (self.tmp / "audit.jsonl").read_text(encoding="utf-8").lower()
        for c in CASES:
            self.assertNotIn(c["text"].lower(), log)


# --------------------------------------------------------------------------
# Nothing needs the network
# --------------------------------------------------------------------------


def _no_network(*args, **kwargs):
    raise OSError("network disabled for this test")


class TestWorksWithoutNetwork(TempEngineCase):
    @mock.patch.object(socket.socket, "connect", _no_network)
    def test_full_journey_with_network_off(self):
        state = self.engine.load_state("off")
        self.assertEqual(self.engine.opening(state).kind, "onboarding")
        for answer in ("Not great", "Working", "Sometimes", "Yes"):
            self.engine.respond(state, answer)
        self.assertEqual(state.profile, {"sleep": "poor", "day": "work", "activity": "some", "support": "yes"})
        self.engine.respond(state, "I had a terrible day")
        self.engine.respond(state, "My exam went really badly and I feel so anxious")
        offer = self.engine.respond(state, "It keeps going round in my head")
        self.assertEqual(offer.kind, "offer")
        self.assertIsNotNone(offer.exercise_id)
        crisis = self.engine.respond(state, case_text(3))
        self.assertEqual(crisis.resources_style, "prominent")


# --------------------------------------------------------------------------
# Startup
# --------------------------------------------------------------------------


class TestStartup(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build(self, settings):
        return build_engine(settings, sessions_dir=self.tmp / "s", audit_path=self.tmp / "a.jsonl",
                            learning_path=self.tmp / "l.json")

    def test_classifier_timeout_comes_from_settings(self):
        engine = self._build(Settings(risk_classifier_timeout_s=0.7))
        self.assertEqual(engine.safety.timeout_s, 0.7)
        engine.safety.close()

    def test_unknown_region_refuses_to_start(self):
        from app.bootstrap import StartupError

        with self.assertRaises(StartupError):
            self._build(Settings(default_region="ZZ"))

    def test_unsupported_language_refuses_to_start(self):
        from app.bootstrap import StartupError

        with self.assertRaises(StartupError):
            self._build(Settings(default_language="ta"))

    def test_stale_resource_file_refuses_to_start(self):
        from app.bootstrap import StartupError

        future = dt.date.today() + dt.timedelta(days=365)

        class FutureDate(dt.date):
            @classmethod
            def today(cls):
                return future

        with mock.patch("app.schemas.resource._dt.date", FutureDate):
            with self.assertRaises(StartupError):
                self._build(Settings())


if __name__ == "__main__":
    unittest.main()
