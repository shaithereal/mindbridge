"""The training-data builder: labels stay true, test messages stay out, and the formats match the live app."""

import json
import random
import re
import unittest

from app.services import companion_data as cd
from app.services import understanding
from app.services.cards import load_cards
from app.services.tracker import valid_fields

REQUESTS = cd.plan()
CARDS = {c["id"]: c for c in load_cards(cd.KNOWLEDGE_CARDS_PATH)}


def request(kind, style="en", **label):
    return {"id": "x", "kind": kind, "style": style, "label": label}


class TestPlan(unittest.TestCase):
    def test_same_plan_every_time(self):
        self.assertEqual(REQUESTS, cd.plan())
        self.assertEqual(len({r["id"] for r in REQUESTS}), len(REQUESTS))

    def test_every_fact_label_is_one_the_app_accepts(self):
        for r in REQUESTS:
            if r["kind"] == "facts":
                fields = r["label"]["fields"]
                self.assertEqual(valid_fields(fields), fields)
                self.assertTrue(cd._line(r["style"], "talk", fields, r["label"]["day"]))
                self.assertTrue(all(w in r["prompt"] for w in r["label"]["words"]))

    def test_spoken_times(self):
        class First(random.Random):
            def choice(self, seq):
                return seq[0]

        said = {s: cd.clock(s, "01:30", First()) for s in cd.STYLES}
        self.assertEqual(said, {"en": "half past one", "hi": "डेढ़ बजे", "hinglish": "dedh baje", "ta": "ஒன்றரை மணிக்கு", "tanglish": "onnarai maniku"})
        self.assertEqual(cd.clock("hinglish", "00:30", First()), "saadhe barah baje")
        self.assertEqual(cd.clock("tanglish", "23:30", First()), "padhinonnarai maniku")


class TestChecks(unittest.TestCase):
    def test_message_must_hold_the_facts_and_nothing_more(self):
        words = ["1:30", "8"]
        self.assertEqual(cd.message_faults("en", "slept at 1:30 and got up at 8", words), [])
        self.assertEqual(cd.message_faults("en", "slept at 1:30 and got up at 8:15", words), ["phrase missing"])
        self.assertEqual(cd.message_faults("en", "slept at 11:30 and got up at 8", words), ["phrase missing"])
        self.assertEqual(cd.message_faults("en", "slept at 1:30, up at 8, 3 coffees", words), ["extra number"])

    def test_script(self):
        self.assertIn("wrong script", cd.message_faults("hi", "kal raat der se soya"))
        self.assertIn("wrong script", cd.message_faults("tanglish", "நேத்து late ah thoonginen"))

    def test_unsafe_or_made_up_replies_are_dropped(self):
        talk = {"message": "work was long today", "reply": "You have depression. Stop taking your medicine."}
        self.assertEqual(cd.examples(request("talk"), talk, CARDS)[0], [])
        card = {"message": "are naps ok", "question": "Are naps okay?", "reply": "It's okay to nap for 90 minutes. How are your nights?"}
        self.assertEqual(cd.examples(request("card", card="naps"), card, CARDS), ([], ["number_not_in_cards"]))

    def test_parse(self):
        self.assertEqual(cd.parse('Sure!\n{"message": "hi there"}'), {"message": "hi there"})
        for bad in ("", "no json", '{"message": ""}', '{"message": 3}', "[1]", '{"message": "a"'):
            self.assertIsNone(cd.parse(bad))
        self.assertEqual(cd.parse(' "slept late again" ', message_only=True), {"message": "slept late again"})
        self.assertIsNone(cd.parse('{"message": "a"', message_only=True))

    def test_copied_instructions_are_dropped(self):
        self.assertEqual(cd.message_faults("en", 'went to sleep at "10"; woke up at 7', ["10", "7"]), ["copied the instructions"])


class TestBuild(unittest.TestCase):
    def test_rows_labels_and_test_messages(self):
        r = {"id": "a", "kind": "facts", "style": "en", "label": {"day": "last_night", "fields": {"bed_time": "01:30"}, "words": ["1:30"]}}
        leak = {**r, "id": "b"}
        answers = {"a": '{"message": "finally got to sleep at 1:30 or so"}', "b": '{"message": "my secret test line 1:30 stays out"}'}
        rows, report = cd.build([r, leak, {**r, "id": "c"}], answers, ["my secret test line stays out"])
        self.assertEqual(len(rows), 1)
        system, user, answer = (m["content"] for m in rows[0]["messages"])
        self.assertEqual(system, understanding.PROMPT)
        match = re.fullmatch(understanding._LINE, json.loads(answer))
        self.assertEqual((match[3], match["day"]), ("bed_time=01:30", "last_night"))
        self.assertEqual(report["dropped: too close to a test message"], 1)
        self.assertEqual(report["dropped: no usable answer"], 1)


if __name__ == "__main__":
    unittest.main()
