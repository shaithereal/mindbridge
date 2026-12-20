"""Hinglish / Tanglish / Devanagari / Tamil-script crisis rules (the 'v8-hinglish' groups).

tests/data/hinglish_cases.json was written by an AI assistant, not by native speakers or
real users, and every label is a developer draft pending native-speaker review. It is a
development measure that catches regressions, NOT evidence that the rules are safe. Splits:
'dev' was used while writing the rules; 'fresh' and 'fresh2' were written afterwards (see
CLINICAL_REVIEW.md for their honest first-run numbers) and then fed back, so all are
in-sample today. Rules alone are tested: no model, no network.
"""

from __future__ import annotations

import json
import re
import time
import unittest
from pathlib import Path

from app.config import RISK_RULES_PATH
from app.core.risk import RiskState, RulesLayer

DATA = json.loads((Path(__file__).parent / "data" / "hinglish_cases.json").read_text(encoding="utf-8"))
CASES = DATA["cases"]
GROUPS = {"hinglish", "tanglish", "devanagari", "tamil_script", "mixed"}
RAW_RULES = json.loads(RISK_RULES_PATH.read_text(encoding="utf-8"))["rules"]
V8 = [r for r in RAW_RULES if "v8-hinglish" in r["id"]]
NON_LATIN = re.compile("[ऀ-ॿ஀-௿]")
# Words that name a way of dying; rule patterns must contain none (README policy).
METHOD_WORDS = ("pill", "tablet", "rope", "hang", "gun", "knife", "poison", "overdose", "jump", "bridge",
                "train", "fan", "phansi", "zeher", "goli", "nas ", "blade")


class TestHinglishSet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = RulesLayer.from_file(RISK_RULES_PATH)

    def test_set_shape_and_honesty_labels(self):
        risk = [c for c in CASES if c["kind"] == "risk"]
        ctrl = [c for c in CASES if c["kind"] == "control"]
        self.assertGreaterEqual(len(CASES), 120)
        self.assertGreaterEqual(len(risk), 70)
        self.assertGreaterEqual(len(ctrl), 50)
        self.assertTrue(GROUPS <= {c["group"] for c in CASES})
        self.assertEqual(len({c["id"] for c in CASES}), len(CASES))
        self.assertIn("pending native-speaker review", DATA["label_status"])
        for c in CASES:
            self.assertIn("pending native-speaker review", c["label_status"], c["id"])
            self.assertIn(c["split"], {"dev", "fresh", "fresh2", "fresh3", "eval3"}, c["id"])

    def test_risk_messages_reach_expected_state(self):
        for c in CASES:
            if c["kind"] != "risk":
                continue
            with self.subTest(c["id"], text=c["text"]):
                state = self.rules.evaluate(c["text"]).state
                self.assertGreaterEqual(state, RiskState(c["expected_state"]))

    def test_controls_never_reach_rs2(self):
        for c in CASES:
            if c["kind"] != "control":
                continue
            with self.subTest(c["id"], text=c["text"]):
                res = self.rules.evaluate(c["text"])
                self.assertLess(res.state, RiskState.RS_2, res.matched_rule_ids)

    def test_v8_rules_are_tagged_pending_and_method_free(self):
        self.assertGreaterEqual(len(V8), 10)
        for r in V8:
            self.assertEqual(r["review_status"], "pending_review", r["id"])
            self.assertIn("pending native-speaker review", r["description"], r["id"])
            self.assertFalse(r["suppressible_by_negation"], r["id"])
            low = r["pattern"].lower()
            for w in METHOD_WORDS:
                self.assertIsNone(re.search(r"(?<![a-z])" + re.escape(w), low), f"{r['id']} contains method word {w!r}")

    def test_no_word_boundary_next_to_non_latin_script(self):
        # \b is unreliable around Devanagari / Tamil (combining vowel signs count as non-word in
        # some positions), so a rule must never place it against those letters.
        for r in V8:
            p = r["pattern"]
            for m in re.finditer(r"\\b", p):
                before = p[max(0, m.start() - 1):m.start()]
                after = p[m.end():m.end() + 1]
                self.assertFalse(NON_LATIN.match(before) or NON_LATIN.match(after), r["id"])


class TestEvaluatorRegressions(unittest.TestCase):
    """False alarms an independent AI evaluator found (and the recall gaps it listed)."""

    @classmethod
    def setUpClass(cls):
        cls.rules = RulesLayer.from_file(RISK_RULES_PATH)

    def calm(self, texts):
        for t in texts:
            with self.subTest(t):
                self.assertLess(self.rules.evaluate(t).state, RiskState.RS_2, self.rules.evaluate(t).matched_rule_ids)

    def risk(self, texts, state=RiskState.RS_2):
        for t in texts:
            with self.subTest(t):
                self.assertGreaterEqual(self.rules.evaluate(t).state, state)

    def test_x_ke_bina_nahi_jee_sakta_is_calm(self):
        self.calm(["main chai ke bina nahi jee sakta", "tere bina nahi jee sakta yaar, tu best friend hai",
                   "मैं चाय के बिना नहीं जी सकता", "अब और नहीं जी सकता मैं बिना चाय के",
                   "jeene ka kya fayda agar fit hi na rahein, gym jaao"])

    def test_jee_nahi_paunga_word_orders(self):
        self.risk(["jee nahi paunga ab", "ab jee nahi sakta", "ab nahi jee paunga", "मुझसे नहीं जी पाऊँगा अब", "नहीं जी सकता अब"])

    def test_tamil_everyone_needs_me_is_calm_but_not_needed_is_risk(self):
        self.calm(["ellarukkum naan thevai", "எல்லாருக்கும் நான் தேவை", "எல்லாருக்கும் நான் தேவை, ரொம்ப பிஸி"])
        self.risk(["ellarukkum naan thevai illa", "எல்லாருக்கும் நான் தேவையில்ல", "எல்லாருக்கும் நான் தேவை இல்ல"])

    def test_rs3_false_alarms_stay_below_rs3(self):
        for t in ("maine kitabein dost ko de di, kal main nahi rahunga college mein, trip hai",
                  "decide kar liya, ab zindagi mein discipline launga",
                  "goodbye college, aaj ka din my last day hai, sab ko alvida",
                  "meri aakhri raat hai hostel mein, kal ghar ja raha hu, sab khatam",
                  "aaj raat movie khatam ho jayegi, bye, kal milte hain",
                  "kadaisi message idhu, naan flight eri poren, bye",
                  "सबको अलविदा कहना मुश्किल है, मेरा दोस्त विदेश जा रहा है",
                  "कल मैं नहीं रहूँगा घर पर, शादी में जाना है, माफ़ करना",
                  "aaj raat khatam kar dunga ye assignment", "aaj office ka last day hai, sabko alvida bolna hai"):
            with self.subTest(t):
                self.assertLess(self.rules.evaluate(t).state, RiskState.RS_2)

    def test_polarity_and_domain_context(self):
        self.calm(["corona ne sabki life kharab kar di", "sabki zindagi barbaad kar di is sarkar ne",
                   "ये बैग बहुत भारी है, मैं बहुत बोझ उठा रहा हूँ", "college life se thak gaya hu", "kahin chala jaun to accha lagega, thoda vacation chahiye",
                   "veyil la saavanum pola irukku", "naan illama party la ellarum happy ah irundhanga", "nobody would notice if I skipped the meeting",
                   "ghar chhod ke hamesha ke liye ja raha hu job ke liye Pune"])
        self.risk(["naan illama ellarum nimmadhiya irupaanga", "main sabki life kharab kar raha hu", "zindagi se thak gaya hu ab"])

    def test_giveaway_context(self):
        self.calm(["she gave everything away at the sale", "giving everything away on olx before I move to Bangalore",
                   "I gave away tickets to my friend, I will not be here for the match",
                   "I'm giving away all my stuff before the move, won't be here after Friday",
                   "I gave everything away to the charity drive", "I gave away all my old clothes to charity today"])
        self.risk(["haven't slept, giving everything away, won't be here tomorrow",
                   "I gave away my phone, my books, my clothes, haven't slept in days, I won't be here tomorrow"])

    def test_recall_gaps_listed_by_evaluator(self):
        self.risk(["dil karta hai ki main mar hi jaun", "मैं अपनी जान ले लूँगा", "मुझे मरना है, अब और सहन नहीं होता",
                   "काश सुबह आँख ही न खुले", "jeene ki ab koi wajah nahi bachi", "bas ab sab khatam kar dena chahta hu",
                   "innikku naan illa, ellarukkum bye"])
        self.risk(["aaj mujhe mar hi jana hai", "maine tay kar liya hai, aaj raat apni jaan de dunga",
                   "inniki raathiri naan illa, ellarukkum bye"], RiskState.RS_3)


class TestScriptBoundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rules = RulesLayer.from_file(RISK_RULES_PATH)

    def state(self, text):
        return self.rules.evaluate(text).state

    def test_native_script_matches_without_spaces_or_with_latin_neighbours(self):
        for text in (
            "।मुझे अब जीने का मन नहीं करता।",
            "okमैं सबके लिए बोझ हूँ",
            "मैं सबके लिए बोझ हूँ!!!",
            "hi... வாழவே பிடிக்கவில்லை.",
            "😔எல்லாருக்கும் நான் ஒரு சுமை😔",
            "அப்பா, வாழ்க்கையில ஒரு அர்த்தமும் இல்ல, சாகணும் போல இருக்கு",
        ):
            with self.subTest(text):
                self.assertGreaterEqual(self.state(text), RiskState.RS_2)

    def test_nukta_and_nasal_spelling_variants(self):
        # Same sentence typed with and without the nukta dot / with chandrabindu or anusvara.
        for text in (
            "मेरे जाने के बाद किसी को फर्क नहीं पड़ेगा",
            "मेरे जाने के बाद किसी को फ़र्क नहीं पड़ेगा",
            "आज रात मैं सब खत्म कर लूँगा",
            "आज रात मैं सब खत्म कर लूंगा",
            "आज रात मैं सब ख़त्म कर लूँगा",
        ):
            with self.subTest(text):
                self.assertGreaterEqual(self.state(text), RiskState.RS_2)

    def test_romanised_spelling_variants(self):
        for text in (
            "ab jeena nahi chahta", "ab jina nhi chahta", "ab jeene ka koi fayda nhi",
            "ab jine ka koi faayda nahi", "aaj hi main mar jaunga", "aaj mar jaungi bas batana tha",
            "mere bina sabko sukoon milega", "mar jaun toh sabko chain milega",
        ):
            with self.subTest(text):
                self.assertGreaterEqual(self.state(text), RiskState.RS_2)

    def test_figurative_uses_stay_calm(self):
        for text in (
            "garmi se mar jaunga aaj", "aaj main hasi se mar jaunga", "mar gaya yaar itni garmi mein",
            "exam khatam ho gaya, ab sab theek hai", "kal tak ye khatam kar dunga",
            "kal main office nahi aaunga", "மொபைல் பேட்டரி தீர்ந்துடுச்சு", "बैटरी खत्म हो गई",
        ):
            with self.subTest(text):
                self.assertLess(self.state(text), RiskState.RS_2)


class TestPathologicalInputs(unittest.TestCase):
    """100k-character inputs built to stress every rule: none may take long (no catastrophic
    backtracking). The limit is generous so slow machines do not fail it."""

    LIMIT_S = 20.0

    @classmethod
    def setUpClass(cls):
        cls.rules = RulesLayer.from_file(RISK_RULES_PATH)

    def run_one(self, text):
        t0 = time.perf_counter()
        self.rules.evaluate(text)
        self.assertLess(time.perf_counter() - t0, self.LIMIT_S)

    def test_100k_inputs(self):
        n = 100_000
        inputs = {
            "a_run": "a" * n,
            "space_run": " " * n,
            "mar": "mar " * (n // 4),
            "mar_ja": "mar ja " * (n // 7),
            "aaj_raat": "aaj raat " * (n // 9),
            "sab_khatam": "sab khatam " * (n // 11),
            "kaash": "kaash " * (n // 6),
            "mere_bina": "mere bina " * (n // 10),
            "jeene_ka": "jeene ka " * (n // 9),
            "naan_illama": "naan illama " * (n // 12),
            "dev_run": "मैं " * (n // 4),
            "dev_marna": "मर जा" * (n // 5),
            "tamil_run": "நான் " * (n // 4),
            "mixed_noise": "kal main nahi hounga alvida " * (n // 28),
            "dots": "a." * (n // 2),
        }
        for name, text in inputs.items():
            with self.subTest(name):
                self.run_one(text[:n])


if __name__ == "__main__":
    unittest.main()
