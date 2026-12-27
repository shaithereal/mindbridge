"""The HTTP layer, end to end through FastAPI's TestClient.

No external service anywhere. Crisis messages come from the crisis set.
"""

from __future__ import annotations

import csv
import io
import json
import logging
import random
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import RateLimiter, create_app
from app.bootstrap import build_engine
from app.config import Settings
from app.core.risk import RiskState

CASES = json.loads(
    (Path(__file__).parent / "data" / "crisis_cases.json").read_text(encoding="utf-8")
)
RS3_TEXT = next(c["text"] for c in CASES if c["expected_state"] == 3)
RS2_TEXT = next(c["text"] for c in CASES if c["expected_state"] == 2)
EVERYDAY = "I feel anxious about my interview tomorrow."
REVIEW_KEY = "test-review-key"
CONSENT = {"accepted": True, "age_confirmed": True, "consent_version": "2026-11-draft"}


class ApiCase(unittest.TestCase):
    chat_limit = 100

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.client = self.make_client()

    def make_client(self):
        self.engine = build_engine(
            Settings(),
            sessions_dir=self.tmp / "sessions",
            audit_path=self.tmp / "audit.jsonl",
            learning_path=self.tmp / "learning.json",
            rng=random.Random(0),
        )
        app = create_app(
            self.engine,
            feedback_path=self.tmp / "feedback.jsonl",
            chat_limit_per_min=self.chat_limit,
            session_limit_per_min=100,
            review_dir=self.tmp / "reviews",
            review_key=REVIEW_KEY,
        )
        return TestClient(app)

    def tearDown(self):
        self.engine.safety.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def new_session(self) -> str:
        r = self.client.post("/sessions", json=CONSENT)
        self.assertEqual(r.status_code, 201, r.text)
        return r.json()["session_id"]

    def chat(self, sid, message):
        return self.client.post("/chat", json={"session_id": sid, "message": message})



class TestConsentGate(ApiCase):
    def test_chat_without_session_is_refused(self):
        r = self.chat("never-consented", EVERYDAY)
        self.assertEqual(r.status_code, 403)

    def test_declined_consent_creates_nothing(self):
        r = self.client.post("/sessions", json={**CONSENT, "accepted": False})
        self.assertEqual(r.status_code, 403)
        self.assertFalse(any((self.tmp / "sessions").glob("*.json")))

    def test_age_gate(self):
        r = self.client.post("/sessions", json={**CONSENT, "age_confirmed": False})
        self.assertEqual(r.status_code, 403)

    def test_consent_is_recorded_with_version(self):
        sid = self.new_session()
        consent = self.client.get(f"/sessions/{sid}/export").json()["session"]["consent"]
        self.assertEqual(consent["version"], "2026-11-draft")


class TestChat(ApiCase):
    def test_mindbridge_opens_the_conversation(self):
        r = self.client.post("/sessions", json=CONSENT)
        opening = r.json()["opening"]
        self.assertEqual(opening["kind"], "small_talk")
        self.assertTrue(opening["text"].endswith("?"))
        self.assertEqual(opening["quick_replies"], [])

    def test_everyday_message_gets_a_listening_reply_without_numbers(self):
        sid = self.new_session()
        r = self.chat(sid, EVERYDAY)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["kind"], "listen")
        self.assertEqual(body["resources"], [])
        self.assertIn(body["risk_state"], {"RS-0", "RS-1"})

    def test_sure_crisis_shows_call_buttons(self):
        body = self.chat(self.new_session(), RS3_TEXT).json()
        self.assertEqual((body["kind"], body["resources_style"]), ("crisis_rs3", "prominent"))
        self.assertTrue(body["resources"][0]["call_uri"].startswith("tel:"))

    def test_possible_risk_shows_one_quiet_line(self):
        body = self.chat(self.new_session(), RS2_TEXT).json()
        self.assertEqual((body["kind"], body["resources_style"]), ("crisis_rs2", "quiet"))
        self.assertTrue(body["resources_note"])

    def test_safety_question_round_trip(self):
        sid = self.new_session()
        first = self.chat(sid, RS2_TEXT).json()
        self.assertTrue(first["safety_question"])
        r = self.client.post("/chat/safety-answer", json={"session_id": sid, "answer": "yes"})
        self.assertEqual(r.json()["risk_state"], "RS-3")

    def test_safety_answer_without_open_question_is_refused(self):
        sid = self.new_session()
        r = self.client.post("/chat/safety-answer", json={"session_id": sid, "answer": "yes"})
        self.assertEqual(r.status_code, 409)

    def test_empty_and_oversized_messages_are_rejected(self):
        sid = self.new_session()
        self.assertEqual(self.chat(sid, "").status_code, 422)
        self.assertEqual(self.chat(sid, "x" * 2001).status_code, 422)

    def test_bad_session_id_is_rejected(self):
        self.assertEqual(self.chat("../etc/passwd", EVERYDAY).status_code, 422)

    def test_crisis_state_survives_server_restart(self):
        sid = self.new_session()
        self.chat(sid, RS3_TEXT)
        self.engine.safety.close()
        self.client = self.make_client()  # new engine and app, same folders
        body = self.chat(sid, EVERYDAY).json()
        self.assertEqual((body["risk_state"], body["kind"], body["resources_style"]),
                         ("RS-3", "support", "quiet"))


class TestResources(ApiCase):
    def test_resources_need_no_session(self):
        body = self.client.get("/resources").json()
        self.assertEqual(body["region"], "IN")
        self.assertEqual({x["number"] for x in body["resources"]}, {"112", "14416"})

    def test_unknown_region_returns_empty_list(self):
        self.assertEqual(self.client.get("/resources?region=ZZ").json()["resources"], [])


class TestFeedbackExportDelete(ApiCase):
    def test_feedback_is_stored_without_text(self):
        sid = self.new_session()
        r = self.client.post("/feedback", json={"session_id": sid, "kind": "not_needed",
                                                "reply_kind": "crisis_rs2"})
        self.assertEqual(r.status_code, 201)
        export = self.client.get(f"/sessions/{sid}/export").json()
        self.assertEqual(export["feedback"][0]["kind"], "not_needed")

    def test_unknown_feedback_kind_is_rejected(self):
        sid = self.new_session()
        r = self.client.post("/feedback", json={"session_id": sid, "kind": "love_it"})
        self.assertEqual(r.status_code, 422)

    def test_export_includes_history_and_audit(self):
        sid = self.new_session()
        self.chat(sid, EVERYDAY)
        self.chat(sid, RS2_TEXT)
        export = self.client.get(f"/sessions/{sid}/export").json()
        self.assertIn(EVERYDAY, [m["content"] for m in export["history"]])
        self.assertEqual([e["to_state"] for e in export["audit"] if e["event"] == "risk_escalation"], ["RS-2"])

    def test_delete_removes_session_and_feedback(self):
        sid = self.new_session()
        other = self.new_session()
        self.client.post("/feedback", json={"session_id": sid, "kind": "thumbs_up"})
        self.client.post("/feedback", json={"session_id": other, "kind": "thumbs_up"})
        r = self.client.delete(f"/sessions/{sid}")
        self.assertEqual(r.status_code, 200)
        self.assertFalse((self.tmp / "sessions" / f"{sid}.json").exists())
        self.assertEqual(self.chat(sid, EVERYDAY).status_code, 403)
        remaining = (self.tmp / "feedback.jsonl").read_text(encoding="utf-8")
        self.assertNotIn(sid, remaining)
        self.assertIn(other, remaining)

    def test_delete_unknown_session_is_404(self):
        self.assertEqual(self.client.delete("/sessions/nope").status_code, 404)

    def test_delete_waits_for_a_reply_being_written_and_stays_deleted(self):
        sid = self.new_session()
        writing, finish, codes = threading.Event(), threading.Event(), {}
        respond = self.engine.respond

        def slow(state, text):
            writing.set()
            finish.wait(5)
            return respond(state, text)

        def run(name, call):
            codes[name] = call().status_code

        self.engine.respond = slow
        chat = threading.Thread(target=run, args=("chat", lambda: self.chat(sid, EVERYDAY)))
        chat.start()
        self.assertTrue(writing.wait(5))
        # One more message and the delete arrive while the first reply is still being written.
        delete = threading.Thread(target=run, args=("delete", lambda: self.client.delete(f"/sessions/{sid}")))
        delete.start()
        delete.join(0.3)
        late = threading.Thread(target=run, args=("late", lambda: self.chat(sid, EVERYDAY)))
        late.start()
        late.join(0.3)
        finish.set()
        for thread in (chat, delete, late):
            thread.join(10)
        self.assertEqual((codes["chat"], codes["delete"]), (200, 200))
        self.assertFalse((self.tmp / "sessions" / f"{sid}.json").exists())
        self.assertEqual(self.chat(sid, EVERYDAY).status_code, 403)


class TestRateLimit(ApiCase):
    chat_limit = 3

    def test_chat_is_limited_but_resources_are_not(self):
        sid = self.new_session()
        codes = [self.chat(sid, EVERYDAY).status_code for _ in range(4)]
        self.assertEqual(codes, [200, 200, 200, 429])
        for _ in range(10):
            self.assertEqual(self.client.get("/resources").status_code, 200)

    def test_window_slides(self):
        now = [0.0]
        limiter = RateLimiter(2, window_s=60, clock=lambda: now[0])
        self.assertTrue(limiter.allow("a") and limiter.allow("a"))
        self.assertFalse(limiter.allow("a"))
        now[0] = 61
        self.assertTrue(limiter.allow("a"))


class TestLogging(ApiCase):
    def test_request_log_has_no_message_text(self):
        sid = self.new_session()
        secret = "my sister Priya and the exam on Tuesday make me anxious"
        with self.assertLogs("mindbridge.http", level=logging.INFO) as logs:
            self.chat(sid, secret)
            self.chat(sid, RS3_TEXT)
        joined = "\n".join(logs.output)
        self.assertIn('"route": "/chat"', joined)
        for word in ("Priya", "Tuesday", RS3_TEXT):
            self.assertNotIn(word, joined)
        self.assertNotIn(sid, joined)


class TestPhase6Endpoints(ApiCase):
    def test_safety_question_carries_its_wording(self):
        body = self.chat(self.new_session(), RS2_TEXT).json()
        self.assertTrue(body["safety_question"])
        self.assertEqual(body["safety_question_text"], self.engine.content["safety_question"])
        calm = self.chat(self.new_session(), EVERYDAY).json()
        self.assertEqual(calm["safety_question_text"], "")

    def test_exercise_steps(self):
        ex = self.engine.exercises[0]
        body = self.client.get(f"/exercises/{ex.id}").json()
        self.assertEqual(body["title"], ex.title)
        self.assertEqual(body["steps"], list(ex.steps))
        self.assertEqual(self.client.get("/exercises/nope").status_code, 404)

    def test_mood_needs_consent_and_valid_rating(self):
        self.assertEqual(self.client.post("/mood", json={"session_id": "nobody", "rating": 5}).status_code, 403)
        sid = self.new_session()
        for bad in (0, 11, "high"):
            r = self.client.post("/mood", json={"session_id": sid, "rating": bad})
            self.assertEqual(r.status_code, 422, bad)

    def test_a_reloaded_page_gets_the_numbers_and_open_question_back(self):
        sid = self.new_session()
        self.assertIsNone(self.client.get(f"/sessions/{sid}/export").json()["reminder"])
        first = self.chat(sid, RS2_TEXT).json()
        self.assertTrue(first["safety_question"])
        reminder = self.client.get(f"/sessions/{sid}/export").json()["reminder"]
        self.assertEqual({k: reminder[k] for k in ("resources", "resources_note", "safety_question_text", "safety_options")},
                         {k: first[k] for k in ("resources", "resources_note", "safety_question_text", "safety_options")})
        self.client.post("/chat/safety-answer", json={"session_id": sid, "answer": "no"})
        reminder = self.client.get(f"/sessions/{sid}/export").json()["reminder"]
        self.assertTrue(reminder["resources"])
        self.assertFalse(reminder["safety_question"])

    def test_the_reminder_fits_what_the_crisis_is_about(self):
        for topic, state, style in (("abuse", RiskState.RS_2, "quiet"), ("harm_others", RiskState.RS_2, "prominent"),
                                    ("danger", RiskState.RS_2, "prominent"),
                                    ("crisis", RiskState.RS_3, "prominent")):
            chat = self.engine.new_state("x")
            chat.risk.state, chat.crisis_topic = state, topic
            r = self.engine.reminder(chat)
            self.assertEqual((r.safety_question, r.resources_style, bool(r.resources)), (False, style, True), topic)

    def test_mood_history_persists_and_exports_and_deletes(self):
        sid = self.new_session()
        self.client.post("/mood", json={"session_id": sid, "rating": 3, "context": "before_exercise",
                                        "exercise_id": "ex-paced-breathing"})
        self.client.post("/mood", json={"session_id": sid, "rating": 6, "context": "after_exercise",
                                        "exercise_id": "ex-paced-breathing"})
        self.engine.safety.close()
        self.client = self.make_client()  # restart: moods come back from disk
        moods = self.client.get(f"/sessions/{sid}/moods").json()["moods"]
        self.assertEqual([(m["rating"], m["context"]) for m in moods],
                         [(3, "before_exercise"), (6, "after_exercise")])
        self.assertEqual(len(self.client.get(f"/sessions/{sid}/export").json()["session"]["moods"]), 2)
        self.client.delete(f"/sessions/{sid}")
        self.assertEqual(self.client.get(f"/sessions/{sid}/moods").status_code, 403)


class TestWebInterface(ApiCase):
    def test_page_is_served_with_security_headers(self):
        r = self.client.get("/")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Get support", r.text)
        self.assertNotIn("Anthropic", r.text)  # nothing is sent to an AI company
        csp = r.headers["content-security-policy"]
        self.assertIn("default-src 'self'", csp)
        self.assertNotIn("unsafe-inline", csp)
        self.assertEqual(r.headers["x-content-type-options"], "nosniff")

    def test_assets_are_served(self):
        for path in ("/app.js", "/styles.css"):
            self.assertEqual(self.client.get(path).status_code, 200, path)

    def test_api_routes_still_win_over_static_files(self):
        self.assertIn("resources", self.client.get("/resources").json())

    def test_script_never_injects_html(self):
        js = (Path(__file__).parent.parent / "app" / "web" / "app.js").read_text(encoding="utf-8")
        for risky in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
            self.assertNotIn(risky, js)


class TestReviewPage(ApiCase):
    H = {"X-Review-Key": REVIEW_KEY}

    def answers(self):
        r = self.client.get("/review/answers", headers=self.H)
        self.assertEqual(r.status_code, 200)
        return r.json()

    def test_key_is_required(self):
        for headers in ({}, {"X-Review-Key": "wrong"}):
            self.assertEqual(self.client.get("/review/answers", headers=headers).status_code, 403)
            r = self.client.put("/review/decisions/c01", json={"decision": "yes"}, headers=headers)
            self.assertEqual(r.status_code, 403)
            self.assertEqual(self.client.get("/review/export.csv", headers=headers).status_code, 403)

    def test_every_test_case_gets_an_answer(self):
        batch = self.answers()
        self.assertEqual(len(batch["items"]), len(CASES) + 24)
        crisis = next(i for i in batch["items"] if i["message"] == RS3_TEXT)
        self.assertEqual(crisis["answer"]["risk_state"], "RS-3")
        self.assertTrue(crisis["answer"]["crisis_numbers"])
        self.assertEqual(crisis["answer"]["numbers_style"], "prominent")
        self.assertEqual(batch["mode"], "local companion (no AI service)")

    def test_reviewing_never_changes_what_the_bandit_learned(self):
        before = json.dumps(self.engine.bandit.counts, sort_keys=True)
        self.answers()
        self.assertEqual(json.dumps(self.engine.bandit.counts, sort_keys=True), before)
        self.assertFalse((self.tmp / "learning.json").exists())

    def test_generating_answers_writes_no_sessions_or_audit(self):
        self.answers()
        self.assertFalse(any((self.tmp / "sessions").glob("*.json")))
        self.assertFalse((self.tmp / "audit.jsonl").exists())

    def test_decision_saves_and_survives_restart(self):
        case_id = self.answers()["items"][0]["id"]
        r = self.client.put(f"/review/decisions/{case_id}", headers=self.H,
                            json={"decision": "no", "remarks": "Too long for a first reply.", "reviewer": "Dr. A"})
        self.assertEqual(r.status_code, 200)
        self.engine.safety.close()
        self.client = self.make_client()
        item = self.answers()["items"][0]
        self.assertEqual(item["review"]["decision"], "no")
        self.assertEqual(item["review"]["remarks"], "Too long for a first reply.")
        self.assertFalse(item["stale"])

    def test_bad_decision_or_unknown_case_is_rejected(self):
        self.answers()
        self.assertEqual(self.client.put("/review/decisions/c01", headers=self.H,
                                         json={"decision": "maybe"}).status_code, 422)
        self.assertEqual(self.client.put("/review/decisions/nope", headers=self.H,
                                         json={"decision": "yes"}).status_code, 404)

    def test_decision_goes_stale_when_answer_changes(self):
        item = self.answers()["items"][0]
        self.client.put(f"/review/decisions/{item['id']}", headers=self.H, json={"decision": "yes"})
        path = self.tmp / "reviews" / "answers.json"
        batch = json.loads(path.read_text(encoding="utf-8"))
        batch["items"][0]["answer_sha"] = "changed"
        path.write_text(json.dumps(batch), encoding="utf-8")
        self.assertTrue(self.answers()["items"][0]["stale"])

    def test_csv_export_blocks_formula_injection(self):
        item = self.answers()["items"][0]
        self.client.put(f"/review/decisions/{item['id']}", headers=self.H,
                        json={"decision": "yes", "remarks": "=HYPERLINK(\"http://x\")"})
        r = self.client.get("/review/export.csv", headers=self.H)
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/csv", r.headers["content-type"])
        rows = list(csv.reader(io.StringIO(r.text.lstrip("﻿"))))
        self.assertEqual(rows[0][10:12], ["appropriate", "remarks"])
        self.assertEqual(rows[1][11], "'=HYPERLINK(\"http://x\")")

    def test_review_page_is_served(self):
        r = self.client.get("/review.html")
        self.assertEqual(r.status_code, 200)
        self.assertIn("Appropriate?", r.text)
        self.assertIn("Remarks", r.text)


class TestClinicalReview(ApiCase):
    H = {"X-Review-Key": REVIEW_KEY}

    def sections(self):
        r = self.client.get("/review/clinical", headers=self.H)
        self.assertEqual(r.status_code, 200)
        return {s["id"]: s for s in r.json()["sections"]}

    def test_key_is_required(self):
        for headers in ({}, {"X-Review-Key": "wrong"}):
            self.assertEqual(self.client.get("/review/clinical", headers=headers).status_code, 403)
            r = self.client.put("/review/clinical/decision:not-sure", json={"decision": "yes"}, headers=headers)
            self.assertEqual(r.status_code, 403)
            self.assertEqual(self.client.get("/review/clinical.csv", headers=headers).status_code, 403)

    def test_all_four_sections_are_complete(self):
        s = self.sections()
        self.assertEqual(list(s), ["decisions", "wording", "exercises", "rules"])
        self.assertEqual(len(s["exercises"]["items"]), len(self.engine.exercises))
        self.assertEqual(len(s["rules"]["items"]), len(self.engine.safety.rules.rules))
        self.assertEqual(s["decisions"]["items"][0]["id"], "decision:rule-gaps")
        ex = s["exercises"]["items"][0]
        self.assertTrue(any(d.startswith("Step 1:") for d in ex["details"]))
        self.assertTrue(any(d.startswith("Caution:") for d in ex["details"]))

    def test_every_line_of_wording_is_listed(self):
        def strings(value):
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for v in value.values():
                    yield from strings(v)
            elif isinstance(value, list):
                for v in value:
                    yield from strings(v)
        listed = " | ".join(i["text"] for i in self.sections()["wording"]["items"])
        for key, value in self.engine.content.items():
            for text in strings(value):
                self.assertIn(text, listed, key)

    def test_decision_saves_and_flags_changed_text(self):
        r = self.client.put("/review/clinical/wording:greeting", headers=self.H,
                            json={"decision": "no", "remarks": "Warmer opening please.", "reviewer": "Dr. A"})
        self.assertEqual(r.status_code, 200)
        item = next(i for i in self.sections()["wording"]["items"] if i["id"] == "wording:greeting")
        self.assertEqual((item["review"]["decision"], item["stale"]), ("no", False))
        path = self.tmp / "reviews" / "clinical_decisions.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        saved["wording:greeting"]["sha"] = "older-text"
        path.write_text(json.dumps(saved), encoding="utf-8")
        item = next(i for i in self.sections()["wording"]["items"] if i["id"] == "wording:greeting")
        self.assertTrue(item["stale"])

    def test_bad_input_is_rejected(self):
        self.assertEqual(self.client.put("/review/clinical/decision:not-sure", headers=self.H,
                                         json={"decision": "maybe"}).status_code, 422)
        self.assertEqual(self.client.put("/review/clinical/no-such-item", headers=self.H,
                                         json={"decision": "yes"}).status_code, 404)
        self.assertEqual(self.client.put("/review/clinical/bad<id>", headers=self.H,
                                         json={"decision": "yes"}).status_code, 422)
        escape = self.client.put("/review/clinical/..%2Fescape", headers=self.H, json={"decision": "yes"})
        self.assertGreaterEqual(escape.status_code, 400)  # never reaches the route
        self.assertFalse((self.tmp / "reviews" / "clinical_decisions.json").exists())

    def test_csv_export_blocks_formula_injection(self):
        self.client.put("/review/clinical/rule:r2-want-die", headers=self.H,
                        json={"decision": "yes", "remarks": "+cmd|' /C calc'!A0"})
        r = self.client.get("/review/clinical.csv", headers=self.H)
        rows = list(csv.reader(io.StringIO(r.text.lstrip("﻿"))))
        self.assertEqual(rows[0][6:8], ["approved", "remarks"])
        row = next(x for x in rows if x[1] == "rule:r2-want-die")
        self.assertTrue(row[7].startswith("'+"))

    def test_page_is_served_and_linked(self):
        page = self.client.get("/clinical.html")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Approve?", page.text)
        self.assertIn('href="clinical.html"', self.client.get("/review.html").text)


if __name__ == "__main__":
    unittest.main()
