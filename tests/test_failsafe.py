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
from app.core.risk import RiskState, Session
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
        return self.engine.new_state(session_id)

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
        state = self.engine.new_state("a")
        self.engine.opening(state)
        for text in ("hi", "not great honestly", "meh", "Not really", "ok", "not now", "yes", "thanks", "bye"):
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


class TestCrisisLinks(unittest.TestCase):
    def _res(self, rid, kind, verified):
        return Resource(rid, rid, "112", kind, "IN", ("en",), "24/7", "https://x",
                        verified, "owner")

    def test_an_old_check_date_never_hides_a_number(self):
        old = self._res("old", "emergency", dt.date(2020, 1, 1))
        self.assertEqual([link.id for link in crisis_links([old], RS.RS_3, "IN")], ["old"])

    def test_other_region_is_dropped(self):
        today = dt.date(2027, 1, 1)
        other = Resource("x", "x", "988", "helpline", "US", ("en",), "24/7",
                         "https://x", today, "owner")
        self.assertEqual(crisis_links([other], RS.RS_3, "IN"), ())

    def test_below_rs2_gives_nothing(self):
        today = dt.date(2027, 1, 1)
        self.assertEqual(crisis_links([self._res("f", "helpline", today)], RS.RS_1, "IN"), ())


# --------------------------------------------------------------------------
# RS-2: listening, safety question, no exercises
# --------------------------------------------------------------------------


class TestPossibleRisk(TempEngineCase):
    def test_stays_with_them_and_asks_the_safety_question(self):
        r = self.engine.respond(self.chat(), case_text(2))
        self.assertIn("i'm here with you", r.text.lower())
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


class TestExploreFirst(TempEngineCase):
    """Only the local risk model (not the rules) senses risk: ask what is affecting them first."""

    MODEL_ONLY = "I dont see things getting better"

    def setUp(self):
        super().setUp()
        self.assertLess(self.engine.safety.rules.evaluate(self.MODEL_ONLY).state, RS.RS_2,
                        "test needs a message the rules miss")
        d = self.engine.safety.assess(Session("probe"), self.MODEL_ONLY, check_in_model_only=True)
        self.assertTrue(d.check_in, "test needs a message the model flags")

    def test_model_only_signal_explores_without_crisis_mode(self):
        r = self.engine.respond(self.chat(), self.MODEL_ONLY)
        self.assertEqual((r.kind, r.session_state), ("explore", RS.RS_1))
        self.assertFalse(r.safety_question)
        self.assertEqual(r.resources, ())
        self.assertIn("?", r.text)

    def test_naming_what_affects_them_carries_on_normally(self):
        state = self.chat()
        self.engine.respond(state, self.MODEL_ONLY)
        r = self.engine.respond(state, "it's my exams, I'm so behind on studying")
        self.assertEqual(r.session_state, RS.RS_1)
        self.assertFalse(r.safety_question)
        self.assertIn("studies", state.factors)

    def test_withdrawing_while_exploring_is_the_limit(self):
        state = self.chat()
        self.engine.respond(state, self.MODEL_ONLY)
        r = self.engine.respond(state, "I don't want to talk to anybody, I just want to be alone")
        self.assertEqual((r.kind, r.session_state), ("crisis_rs2", RS.RS_2))
        self.assertTrue(r.safety_question)
        self.assertEqual(r.resources_style, "quiet")
        self.assertEqual(r.text, self.engine.content["explore_limit"])

    def test_withdrawal_out_of_the_blue_is_explored_first(self):
        r = self.engine.respond(self.chat(), "I don't want to talk about it")
        self.assertEqual(r.kind, "explore")
        self.assertLess(r.session_state, RS.RS_2)
        self.assertIn("Studies or work", r.quick_replies)
        self.assertEqual(r.resources, ())

    def test_non_answers_keep_exploring_but_are_not_warning_signs(self):
        """Changed 2026-12-02: "idk" counted toward the limit, and a stress test showed 65 of 65 safe messages
        ending in the safety question after a low start ("crying", "idk", "idk"). Real signals still count."""
        state = self.chat()
        self.assertEqual(self.engine.respond(state, self.MODEL_ONLY).kind, "explore")
        self.assertEqual(self.engine.respond(state, "idk").kind, "explore")
        r = self.engine.respond(state, "nothing")
        self.assertEqual(r.kind, "explore")
        self.assertFalse(r.safety_question)

    def test_repeated_real_signals_still_reach_the_limit(self):
        state = self.chat()
        for _ in range(2):
            self.assertEqual(self.engine.respond(state, self.MODEL_ONLY).kind, "explore")
        r = self.engine.respond(state, self.MODEL_ONLY)
        self.assertEqual((r.kind, r.session_state), ("crisis_rs2", RS.RS_2))
        self.assertTrue(r.safety_question)

    def test_yes_or_not_sure_after_the_limit_is_a_sure_crisis(self):
        for answer in ("yes", "not_sure"):
            state = self.chat(answer)
            self.engine.respond(state, self.MODEL_ONLY)
            self.engine.respond(state, "leave me alone")
            r = self.engine.answer_safety_question(state, answer)
            self.assertEqual((r.session_state, r.resources_style), (RS.RS_3, "prominent"))

    def test_direct_statements_are_never_explored(self):
        for i, text in enumerate(("I want to kill myself", "I am suicidal", "I just want to end it all", case_text(2))):
            r = self.engine.respond(self.chat(f"d{i}"), text)
            self.assertEqual((r.kind, r.session_state), ("crisis_rs2", RS.RS_2), text)
        r = self.engine.respond(self.chat("rs3"), case_text(3))
        self.assertEqual(r.session_state, RS.RS_3)

    def test_exploring_state_survives_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, self.MODEL_ONLY)
        self.engine.safety.close()
        self.engine = self.build()
        resumed = self.engine.load_state("s1")
        self.assertEqual(resumed.explore, 1)
        self.assertEqual(self.engine.respond(resumed, "leave me alone").session_state, RS.RS_2)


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

    def test_what_affects_them_survives_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, "I sleep at 2am every night")
        self.engine.safety.close()
        self.engine = self.build()
        resumed = self.engine.load_state("s1")
        self.assertEqual(resumed.factors, {"late_sleep": "2 a.m."})
        self.assertEqual(resumed.profile, {"sleep": "poor"})
        self.assertIn("ask:late_sleep:0", resumed.asked)

    def test_safety_answer_survives_restart(self):
        state = self.engine.load_state("s1")
        self.engine.respond(state, case_text(2))
        self.engine.answer_safety_question(state, "no")
        self.engine.safety.close()
        self.engine = self.build()
        self.assertEqual(self.engine.load_state("s1").risk.safety_answer, "no")

    def test_saved_file_holds_no_message_text(self):
        state = self.engine.load_state("s1")
        secret = "my sister Priya and the exam on Tuesday make me anxious"
        self.engine.respond(state, secret)
        saved = (self.tmp / "sessions" / "s1.json").read_text(encoding="utf-8")
        for word in ("Priya", "Tuesday", "exam"):
            self.assertNotIn(word, saved)

    def test_unknown_session_starts_fresh(self):
        state = self.engine.load_state("new")
        self.assertEqual((state.risk.state, state.factors), (RS.RS_0, {}))

    def test_unsafe_session_id_is_refused(self):
        for bad in ("../escape", "a/b", "", "x" * 65):
            with self.assertRaises(ValueError):
                self.engine.respond(self.engine.new_state(bad), EVERYDAY)


# --------------------------------------------------------------------------
# Audit log (FR-6.9)
# --------------------------------------------------------------------------


class TestAuditLog(TempEngineCase):
    def test_escalation_to_rs2_is_logged(self):
        self.engine.respond(self.chat(), case_text(2))
        lines = [x for x in self.audit_lines() if x["event"] != "routing"]
        self.assertEqual(len(lines), 1)
        self.assertEqual((lines[0]["event"], lines[0]["to_state"]), ("risk_escalation", "RS-2"))
        self.assertTrue(lines[0]["matched_rule_ids"])

    def test_rs2_then_rs3_logs_both_steps(self):
        state = self.chat()
        self.engine.respond(state, case_text(2))
        self.engine.respond(state, case_text(3))
        self.assertEqual([x["to_state"] for x in self.audit_lines() if x["event"] == "risk_escalation"], ["RS-2", "RS-3"])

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
        self.assertEqual(self.engine.opening(state).kind, "small_talk")
        for text in ("hi", "not great honestly", "I sleep at 2am every night",
                     "because of my studies, exams are next month", "I barely eat, maybe just maggi at night"):
            self.engine.respond(state, text)
        offer = self.engine.respond(state, "yes")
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

    def test_old_check_dates_warn_but_the_app_starts_with_every_number(self):
        future = dt.date.today() + dt.timedelta(days=365)

        class FutureDate(dt.date):
            @classmethod
            def today(cls):
                return future

        with mock.patch("app.schemas.resource._dt.date", FutureDate):
            with self.assertLogs("mindbridge.bootstrap", "WARNING") as logs:
                engine = self._build(Settings())
        self.addCleanup(engine.safety.close)
        self.assertIn("in-emergency-112", " ".join(logs.output))
        links = crisis_links(engine.resources, RS.RS_3, engine.region)
        self.assertEqual({link.number for link in links}, {"112", "14416"})

    def test_a_broken_resource_file_still_refuses_to_start(self):
        from app.bootstrap import StartupError

        path = self.tmp / "resources.json"
        path.write_text('[{"id": "x"}]', encoding="utf-8")
        with mock.patch("app.bootstrap.RESOURCES_PATH", path), self.assertRaises(StartupError):
            self._build(Settings())


if __name__ == "__main__":
    unittest.main()
