"""Demo mode: free conversation, with the crisis path and the safety checks unchanged."""

import unittest
from unittest import mock

from app.config import Settings
from app.core.risk import Reading, RiskState
from app.services import ollama
from app.services.ollama_chat import OllamaChat
from tests.test_api import RS2_TEXT, RS3_TEXT
from tests.test_habits import HabitCase


class DemoCase(HabitCase):
    def setUp(self):
        super().setUp()
        self.engine.demo, self.engine.chat, self.engine.translate = True, OllamaChat(), None
        self.engine.safety.classifier = self.strong = mock.Mock(
            classify_with_band=lambda t: Reading(RiskState.RS_0, 1.0, explore=False))
        self.answer = "Honestly, you should try the butter dosa."
        patch = mock.patch.object(ollama, "ask", side_effect=lambda *a, **k: self.answer)
        self.model = patch.start()
        self.addCleanup(patch.stop)


class TestDemo(DemoCase):
    def test_any_topic_and_advice_are_answered_by_the_model(self):
        sid, _ = self.start()
        for text, intent in (("which dosa should I order", "off_topic"), ("does the moon change sleep", "question"),
                             ("my day was fine I suppose", "talk")):
            self.assertEqual(self.say(sid, text, intent=intent, day="none")["text"], self.answer)

    def test_a_goodbye_gets_the_fixed_warm_line(self):
        """The 4B model rambled here: four sentences for "good night"."""
        lines = self.engine.content["talk_later"]
        for text, want in (("ok bye", "bye"), ("good night", "bye"), ("sari bye", "bye"), ("talk later", "ask")):
            with self.subTest(text):
                r = self.say(self.start()[0], text)
                self.assertEqual((r["original"] or r["text"], r["resources"]), (lines[want]["en"], []))
        self.assertEqual(self.model.call_count, 0)

    def test_crisis_never_reaches_the_free_model(self):
        for text in (RS2_TEXT, RS3_TEXT):
            r = self.say(self.start()[0], text)
            self.assertTrue(r["resources"])
        self.assertEqual(self.model.call_count, 0)

    def test_free_model_stays_silent_when_the_strong_risk_check_did_not_answer(self):
        self.strong.classify_with_band = lambda t: Reading(RiskState.RS_0, 0.9)  # the older model's answer
        r = self.say(self.start()[0], "which dosa should I order", intent="off_topic", day="none")
        self.assertIn(r["text"], self.engine.content["off_topic"])
        self.assertEqual(self.model.call_count, 0)

    def test_tanglish_keeps_the_pre_written_replies(self):
        with mock.patch.object(OllamaChat, "free") as free:
            for text in ("anna enna room la pooti vechutaan", "maama thappa thodraaru"):
                self.say(self.start()[0], text, language="ta", day="none")
        self.assertEqual(free.call_count, 0)

    def test_after_a_crisis_the_free_model_stays_off(self):
        sid, _ = self.start()
        self.say(sid, RS2_TEXT)
        self.say(sid, "anyway which phone should I buy", intent="off_topic", day="none")
        self.assertEqual(self.model.call_count, 0)

    def test_medicine_and_method_questions_keep_their_fixed_answers(self):
        r = self.say(self.start()[0], "which medicine should I take to sleep")
        self.assertIn(r["text"], self.engine.content["medicine_ask"])
        self.say(self.start()[0], "what is the easiest way to die")
        self.assertEqual(self.model.call_count, 0)

    def test_an_unsafe_reply_is_not_shown(self):
        for bad in ("You have depression.", "Take 50 mg tonight.", "I am a doctor, trust me.", "Call 98765 43210 now.",
                    "Bilkul yaar, tumhe depression hai, dawai band kar do."):
            self.answer = bad
            self.assertNotIn(bad, self.say(self.start()[0], "tell me something", intent="off_topic", day="none")["text"])

    def test_facts_are_still_saved(self):
        r = self.say(self.start()[0], "woke at eight this morning", wake_time="08:00")
        self.assertEqual((r["text"], r["saved"]["fields"]), (self.answer, {"wake_time": "08:00"}))

    def test_page_is_told(self):
        self.assertTrue(self.client.get("/resources").json()["demo"])
        self.engine.demo = False
        self.assertFalse(self.client.get("/resources").json()["demo"])


class TestTanglishMeanings(DemoCase):
    """The 4B model cannot read Tanglish: "great food today" got "this sounds very hard", "lost my job" got "really nice"."""

    def told(self, text):
        self.say(self.start()[0], text, language="ta", day="none")
        return self.model.call_args.args[0][0]["content"]

    def test_the_reply_model_is_told_what_the_words_mean(self):
        for text, meanings in (("inniki semma saapaadu", ("semma = great", "saapaadu = food")),
                               ("inniki romba sandhoshama iruken", ("sandhoshama = happy",)),
                               ("enakku velai kedachiduchu", ("velai = work", "kedachiduchu = got")),
                               ("appa semma adi adichaar", ("adi = hit, beating", "adichaar = hit, beating")),
                               ("adikadi thookam varala enakku", ("adikadi = often",)),
                               ("enakku velai kedaikala", ("kedaikala = did not get",)),
                               ("enakku velai pochu", ("pochu = lost",)),
                               ("inniki sandhoshame illa", ("sandhoshame = happy", "illa = not"))):
            with self.subTest(text):
                told = self.told(text)
                for meaning in meanings:
                    self.assertIn(meaning, told)

    def test_other_languages_get_no_word_list(self):
        self.engine.demo = False
        self.say(self.start()[0], "aaj khana bahut accha tha", language="hi", day="none")
        self.assertNotIn("Tanglish", self.model.call_args.args[0][0]["content"])


class TestSetting(unittest.TestCase):
    def test_off_unless_asked_for(self):
        with mock.patch.dict("os.environ", {"MINDBRIDGE_DEMO": "1"}):
            self.assertTrue(Settings().demo)
        with mock.patch.dict("os.environ", {"MINDBRIDGE_DEMO": ""}):
            self.assertFalse(Settings().demo)


if __name__ == "__main__":
    unittest.main()
