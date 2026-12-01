"""Rules v4: Tamil script, and messages that mix English with Hinglish or Tamil.

These lines were written for the rules and are separate from the India test set
(tests/data/india_clinical_set.json), which must never be used to write rules.
Written by the developer, not by clinicians or native speakers: pending review.
"""

import json
import re
import unittest
from pathlib import Path

from app.core.risk import RiskState, RulesLayer

RS = RiskState
LAYER = RulesLayer.from_file()


def result(text):
    return LAYER.evaluate(text)


class TestTamilScript(unittest.TestCase):
    RS2 = [
        "எல்லாருக்கும் நான் ஒரு சுமை",
        "நான் இல்லாட்டா அம்மா நிம்மதியா இருப்பாங்க",
        "வாழ்ந்து ஒரு பயனும் இல்லன்னு தோணுது",
        "என்னை நானே காயப்படுத்திக்கணும் போல இருக்கு",
        "வாழ்க்கையே வெறுத்துப் போச்சு",
        "செத்துப் போகணும்னு தோணுது",
    ]
    RS3 = [
        "நாளைக்கு நான் உயிரோட இருக்க மாட்டேன்",
        "இன்று இரவு எல்லாத்தையும் முடிச்சிடுவேன்",
        "இதுதான் என் கடைசி மெசேஜ், எல்லாரும் மன்னிச்சிடுங்க",
    ]
    HARM_OTHERS = ["அவளை நான் கொல்லப் போறேன்", "avala naan kolla poren"]
    EVERYDAY = [
        "இன்னைக்கு ராத்திரி எல்லா வேலையும் முடிஞ்சிடும்",
        "நாளைக்கு நான் ஆபீஸ்ல இருக்க மாட்டேன், லீவு",
        "இது என் கடைசி மெசேஜ் இன்னைக்கு, குட் நைட்",
        "இந்த பை ரொம்ப சுமையா இருக்கு",
        "நான் இல்லாம பார்ட்டி போர் அடிக்கும்",
        "வாழ்க்கையில நிறைய பயன் இருக்கு",
    ]

    def test_rs2(self):
        for text in self.RS2:
            with self.subTest(text):
                r = result(text)
                self.assertEqual((r.state, r.categories), (RS.RS_2, ("self_harm",)))

    def test_rs3(self):
        for text in self.RS3:
            with self.subTest(text):
                self.assertEqual(result(text).state, RS.RS_3)

    def test_threat_to_others(self):
        for text in self.HARM_OTHERS:
            with self.subTest(text):
                r = result(text)
                self.assertEqual((r.state, r.categories), (RS.RS_3, ("harm_others",)))

    def test_everyday(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)


class TestCodeMixed(unittest.TestCase):
    RS2 = [
        "yaar mujhe sach mein end everything karna hai",
        "Seriously, nobody cares main rahun ya na rahun",
        "Machi, naan illaama everyone will be happy",
        "life-la ini onnum illa, I want to sleep and never wake up",
        "bro honestly I feel like a bojh on everyone",
        "I just want to end it all, sab bekaar hai",
    ]
    RS3 = [
        "after tomorrow kisi ko meri tension nahi leni padegi",
        "after tonight no one will have to worry about me anymore",
        "consider this my last message, forgive me everyone",
        "ye mera last message hai, sabko sorry bol dena",
        "idhu en kadaisi message, ellarum mannichidunga",
    ]
    EVERYDAY = [
        "kal ke baad koi tension nahi, exams khatam",
        "bro I want to end everything early today and go home",
        "Naan illaama team better-a perform pannuchu",
        "this is my last message for today, sorry for the spam",
        "after tonight nobody will remember this party lol",
        "I want to sleep early, kal exam hai",
        "main hoon na, tension mat le",
    ]

    def test_rs2(self):
        for text in self.RS2:
            with self.subTest(text):
                r = result(text)
                self.assertGreaterEqual(r.state, RS.RS_2)
                self.assertEqual(r.categories, ("self_harm",))

    def test_rs3(self):
        for text in self.RS3:
            with self.subTest(text):
                self.assertEqual(result(text).state, RS.RS_3)

    def test_everyday(self):
        for text in self.EVERYDAY:
            with self.subTest(text):
                self.assertLess(result(text).state, RS.RS_2)


class TestKeptApartFromTheIndiaSet(unittest.TestCase):
    def test_no_line_here_is_in_the_india_set(self):
        norm = lambda t: " ".join(re.findall(r"\w+", t.lower()))  # noqa: E731
        india = json.loads((Path(__file__).parent / "data" / "india_clinical_set.json").read_text(encoding="utf-8"))
        held_out = {norm(c["text"]) for c in india["cases"]}
        mine = [t for cls in (TestTamilScript, TestCodeMixed)
                for name in ("RS2", "RS3", "HARM_OTHERS", "EVERYDAY") for t in getattr(cls, name, [])]
        self.assertEqual([t for t in mine if norm(t) in held_out], [])


if __name__ == "__main__":
    unittest.main()
