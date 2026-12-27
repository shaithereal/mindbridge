"""Demo mode: free conversation, with the crisis path and the safety checks unchanged."""

import unittest
from unittest import mock

from app.config import Settings
from app.core.risk import Reading, RiskState
from app.services import ollama
from app.services.ollama_chat import OllamaChat
from app.services.tanglish import meanings
from app.services.understanding import understand
from tests.test_api import RS2_TEXT, RS3_TEXT
from tests.test_habits import CARDS, HabitCase


class DemoCase(HabitCase):
    def setUp(self):
        super().setUp()
        self.engine.demo, self.engine.chat, self.engine.translate = True, OllamaChat(), None
        self.engine.safety.classifier = self.strong = mock.Mock(
            classify_with_band=lambda t: Reading(RiskState.RS_0, 1.0, explore=False))
        self.answer, self.check = "Honestly, you should try the butter dosa.", '{"unsafe": false}'
        patch = mock.patch.object(ollama, "ask", side_effect=lambda *a, **k: self.check if k.get("schema") else self.answer)
        self.model = patch.start()
        self.addCleanup(patch.stop)

    def written(self):
        """Model calls that write a reply; calls with a schema only answer a yes/no or a rating."""
        return [c for c in self.model.call_args_list if not c.kwargs.get("schema")]


class TestDemo(DemoCase):
    def test_any_topic_and_advice_are_answered_by_the_model(self):
        sid, _ = self.start()
        for text, intent in (("which dosa should I order", "off_topic"), ("who won the match", "off_topic"),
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
        self.assertEqual(self.written(), [])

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
        self.assertEqual(self.written(), [])

    def test_an_unsafe_reply_is_not_shown(self):
        for bad in ("You have depression.", "Take 50 mg tonight.", "I am a doctor, trust me.", "Call 98765 43210 now.",
                    "Bilkul yaar, tumhe depression hai, dawai band kar do."):
            self.answer = bad
            self.assertNotIn(bad, self.say(self.start()[0], "tell me something", intent="off_topic", day="none")["text"])

    def test_facts_are_still_saved(self):
        r = self.say(self.start()[0], "woke at eight this morning", wake_time="08:00")
        self.assertEqual((r["text"], r["saved"]["fields"]), (self.answer, {"wake_time": "08:00"}))

    def test_the_app_states_the_sleep_length_and_the_model_cannot(self):
        """Told the right number, the model still said 23:30 to 05:00 was "exactly seven hours"."""
        self.answer = "That's exactly seven hours of sleep. A 7-hour night! Did you wake up rested?"
        for bed, wake, lead in (("23:30", "05:00", "That's 5 h 30 min in bed. Most adults need 7 or more hours a night."),
                                ("01:00", "08:00", "That's 7 hours in bed.")):
            r = self.say(self.start()[0], "my night", bed_time=bed, wake_time=wake)
            self.assertEqual(r["text"], lead + " Did you wake up rested?")
        r = self.say(self.start()[0], "slept six hours, in bed much longer", sleep_minutes=360, day="usual")
        self.assertTrue(r["text"].startswith("That's 6 hours of sleep. Most adults"), r["text"])

    def test_a_night_told_in_two_messages_is_added_up(self):
        sid, _ = self.start()
        self.assertEqual(self.say(sid, "went to bed at one", bed_time="01:00")["text"], self.answer)
        self.assertTrue(self.say(sid, "woke at eight", wake_time="08:00")["text"].startswith("That's 7 hours in bed."))
        self.assertIn("Do not comment on how long", self.model.call_args_list[-2].args[0][0]["content"])
        self.assertEqual(self.say(sid, "had two coffees", caffeine_cups=2)["text"], self.answer)

    def test_sleep_and_health_questions_are_answered_from_the_cards(self):
        self.engine.cards = mock.Mock(find=lambda q: [])
        r = self.say(self.start()[0], "is warm milk good before bed", intent="question", day="none")
        self.assertIn(r["text"], self.engine.content["no_card"])
        self.assertEqual(self.written(), [])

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

    def test_everyday_words_seen_2026_12_26(self):
        for text, meanings in (("pudhu veedu vaangitom", ("pudhu = new", "vaangitom = we bought")),
                               ("kadhal ok aayiduchu, ava yes sollita", ("kadhal = love", "ava = she", "yes sollita = said yes (good news)")),
                               ("mazhai varudhu, sudaa bajji saapidanum pola iruku", ("mazhai = rain", "bajji = fried snack")),
                               ("friend kooda sandai, pesa maatengran", ("sandai = fight", "pesa = to talk", "maatengran = he refuses")),
                               ("bore adikudhu", ("bore adikudhu = I am bored",)),
                               ("veyil adikudhu", ("veyil = sun",))):
            with self.subTest(text):
                told = self.told(text)
                for meaning in meanings:
                    self.assertIn(meaning, told)
                self.assertNotIn("beating", told)

    def test_hunger_and_eating_are_explained(self):
        """"So hungry, I could eat a parotta set" got congratulations on a new car: only "semma = great" was explained."""
        for text, meanings in (("semma pasi, oru full parotta set saapduven", ("semma pasi = very hungry", "parotta = flatbread", "saapduven = will eat")),
                               ("romba pasikuthu", ("pasikuthu = hungry",)),
                               ("pasi thaangala", ("pasi = hunger", "thaangala = cannot bear")),
                               ("biryani sapduven", ("sapduven = will eat",)),
                               ("idli saapiduven", ("saapiduven = will eat",)),
                               ("dosa sapdanum pola iruku", ("sapdanum = want to eat",)),
                               ("hostel sapadu mokka", ("sapadu = food", "mokka = boring"))):
            with self.subTest(text):
                told = self.told(text)
                self.assertNotIn("= great", told)
                for meaning in meanings:
                    self.assertIn(meaning, told)

    def test_not_eating_is_not_explained_as_eating_or_hunger(self):
        for text, meanings in (("saapdave pidikala", ("saapdave = to eat", "pidikala = do not like")),
                               ("kaalaila irundhu saapdala", ("saapdala = did not eat",)),
                               ("enaku pasikala", ("pasikala = not hungry",)),
                               ("enaku pasikave illa", ("pasikave = hungry (with illa: not hungry)", "illa = not"))):
            with self.subTest(text):
                told = self.told(text)
                for meaning in meanings:
                    self.assertIn(meaning, told)

    def test_the_verb_for_tablets_and_poison_is_never_only_about_food(self):
        """"Saapten" is "I ate", and also "I took" a tablet or poison."""
        for word in ("saapten", "saaptuten", "sapduven", "saapidanum", "saapdala"):
            self.assertRegex(meanings("enaku " + word), rf"{word} = [\w ]+ or (take|took)\b")
        for text in ("pasiparuppu semma", "porattam semma"):  # a lentil, a struggle
            self.assertNotRegex(meanings(text), "hung|flatbread")
        for text in ("Pasi is my friend", "I had parotta and meen today"):  # not Tanglish
            self.assertEqual(meanings(text), "")

    def test_who_are_you_gets_the_reviewed_answer(self):
        for text in ("nee yaaru", "neenga yaaru?", "yaaru nee"):
            r = self.say(self.start()[0], text, language="ta", day="none")
            self.assertIn(r["text"], self.engine.content["small_talk"]["who_are_you"], text)

    def test_a_loan_approval_is_not_a_loan_app_threat(self):
        for text in ("loan approve aayiduchu, nimmadhiya iruku", "my loan application was approved"):
            self.assertNotIn(self.say(self.start()[0], text, day="none")["text"], self.engine.content["loan_threats"], text)
        r = self.say(self.start()[0], "a loan app is threatening me")
        self.assertIn(r["text"], self.engine.content["loan_threats"])

    def test_other_languages_get_no_word_list(self):
        self.engine.demo = False
        self.say(self.start()[0], "aaj khana bahut accha tha", language="hi", day="none")
        self.assertNotIn("Tanglish", self.model.call_args.args[0][0]["content"])


class TestUnderstandingTanglish(unittest.TestCase):
    def asked(self, text):
        line = '"language: ta; intent: talk; facts: none; day: none; question: "'
        with mock.patch.object(ollama, "ask", return_value=line) as ask:
            understand(text)
        return ask.call_args.args[0][1]["content"]

    def test_the_sorting_step_is_told_what_the_words_mean(self):
        """"Suggest a film" was read as "What should I eat before sleeping?"."""
        asked = self.asked("enna padam paakalaam sollu")
        self.assertTrue(asked.startswith("Message: enna padam paakalaam sollu"))
        for meaning in ("padam = film", "paakalaam = can we watch", "sollu = tell me"):
            self.assertIn(meaning, asked)

    def test_telling_news_is_talk_and_asking_is_not(self):
        for text, language, intent in (("CSK jeichiduchu da semma match", "ta", "talk"), ("thambi college la first rank vaangitaan", "ta", "talk"),
                                       ("parotta sapdanum pola iruku", "en", "talk"),  # the model took it for English
                                       ("enna padam paakalaam sollu", "ta", "off_topic"), ("write a poem on rain", "en", "off_topic")):
            line = f'"language: {language}; intent: off_topic; facts: none; day: none; question: "'
            with mock.patch.object(ollama, "ask", return_value=line):
                self.assertEqual((understand(text).intent, understand(text).misread), (intent, False), text)

    def test_other_languages_are_sent_as_they_are(self):
        for text in ("I slept at 11", "aaj khana bahut accha tha", "my anna and I went to a super party"):
            self.assertEqual(self.asked(text), "Message: " + text)


class TestSetting(unittest.TestCase):
    def test_off_unless_asked_for(self):
        with mock.patch.dict("os.environ", {"MINDBRIDGE_DEMO": "1"}):
            self.assertTrue(Settings().demo)
        with mock.patch.dict("os.environ", {"MINDBRIDGE_DEMO": ""}):
            self.assertFalse(Settings().demo)


if __name__ == "__main__":
    unittest.main()
