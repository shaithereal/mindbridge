"""Sleep and habit tracking, fact cards and topic routing, with a scripted stand-in for the 4B model."""

import datetime as dt
import json
import time
import unittest
from unittest import mock

from app.config import KNOWLEDGE_CARDS_PATH, MODEL_CACHE_DIR, Settings
from app.core.risk import Reading, RiskState
from app.services import conversation, ollama
from app.services import translate as translate_module
from app.services.chat_model import screen_reply
from app.services.cards import CardSearch, load_cards
from app.services.ollama_chat import OllamaChat, answer_faults
from app.services.romanise import romanise
from app.services.tracker import date_for, slept, valid_fields
from app.services.translate import FOLDER, TranslationError, translate, translation_faults
from app.services.understanding import Understood, has_work, plain_bye, talk_later, understand
from tests.test_api import RS2_TEXT, ApiCase, CONSENT

CARDS = load_cards(KNOWLEDGE_CARDS_PATH)


class TestFacts(unittest.TestCase):
    def test_night_across_midnight(self):
        self.assertEqual(slept({"bed_time": "23:45", "wake_time": "06:15"}), 390)
        self.assertEqual(slept({"bed_time": "01:30", "wake_time": "08:00"}), 390)
        self.assertEqual(slept({"bed_time": "01:30", "wake_time": "08:00", "sleep_minutes": 300}), 300)
        self.assertIsNone(slept({"bed_time": "01:30"}))

    def test_dates(self):
        noon, late = dt.datetime(2026, 12, 25, 12), dt.datetime(2026, 12, 26, 1, 30)
        self.assertEqual(date_for("last_night", noon), "2026-12-25")
        self.assertEqual(date_for("yesterday", noon), "2026-12-24")
        self.assertEqual(date_for("today", late), "2026-12-25")  # 1:30 a.m. still belongs to the day before
        for day in ("usual", "unclear", "none"):
            self.assertIsNone(date_for(day, noon))

    def test_one_bad_value_does_not_lose_the_rest(self):
        raw = {"bed_time": "25:00", "caffeine_cups": 3, "nap_minutes": 9000, "awakenings": True, "screen_in_bed": False}
        self.assertEqual(valid_fields(raw), {"caffeine_cups": 3, "screen_in_bed": False})


class TestUnderstand(unittest.TestCase):
    def test_reads_the_model_answer(self):
        answer = "language: hi; intent: talk; facts: bed_time=01:00, sleep_quality=9, screen_in_bed=maybe, caffeine_cups=two, awakenings=0; day: last_night; question: "
        with mock.patch.object(ollama, "ask", return_value=json.dumps(answer)):
            self.assertEqual(understand("x"), Understood("hi", "talk", "last_night", {"bed_time": "01:00", "awakenings": 0}, "x"))

    def test_tanglish_words_and_script_settle_the_language(self):
        for text, said, want in (("sari, naan apram pesuren", "hi", "ta"), ("kadaiku poitu paal vaangitu varen", "en", "ta"),
                                 ("theek hai, baad mein baat karte hain", "hi", "hi"), ("ok, I'll talk later", "en", "en"),
                                 ("मेरा दोस्त naan खाता है", "ta", "hi"), ("சரி, அப்புறம் பேசுறேன்", "hi", "ta")):
            answer = f"language: {said}; intent: talk; facts: none; day: none; question: "
            with self.subTest(text), mock.patch.object(ollama, "ask", return_value=json.dumps(answer)):
                self.assertEqual(understand(text).language, want)

    def test_tanglish_telling_is_not_a_question(self):
        told, asked = "talk", "question"
        for text, said, want in (("kadaiku poitu paal vaangitu varen", "question", told), ("bank ku poitu varen da", "off_topic", told),
                                 ("thuni thovachitu varen, wait pannu", "question", told),
                                 ("madhyanam thoongradhu nalladha", "question", asked), ("epdi seekiram thoonguven", "question", asked),
                                 ("naan romba late ah thoonguren, enna pannanum", "question", asked),
                                 ("yen nadu raathiri mulikuren", "question", asked), ("naan coffee kudikuren, adhu ok va?", "question", asked),
                                 ("maathirai podaporen", "medical", "medical"), ("is it ok to nap when I open the kitchen", "question", asked)):
            answer = f"language: ta; intent: {said}; facts: none; day: none; question: What should I eat for breakfast?"
            with self.subTest(text), mock.patch.object(ollama, "ask", return_value=json.dumps(answer)):
                known = understand(text)
                self.assertEqual((known.intent, known.misread), (want, want != said))

    def test_unexpected_answer_raises(self):
        with mock.patch.object(ollama, "ask", return_value='"language: en; intent: hack; facts: none; day: none; question: "'):
            self.assertRaises(ValueError, understand, "x")


class TestCards(unittest.TestCase):
    def test_every_card_is_sourced_and_not_called_clinically_approved(self):
        self.assertTrue(all(c["status"] == "developer_reviewed" for c in CARDS))

    def test_food_and_drink_without_a_card_finds_none(self):
        """"Milk before bed" matched the alcohol card."""
        search = CardSearch(CARDS, MODEL_CACHE_DIR)
        if not search.available:
            self.skipTest("embedding model not downloaded")
        for q in ("Is it okay to drink milk before bed?", "Is it okay to drink water before bed?"):
            self.assertEqual(search.find(q), [], q)
        self.assertEqual(search.find("Is it okay to drink coffee with milk at night?")[0]["id"], "caffeine-timing")

    def test_finds_and_refuses(self):
        search = CardSearch(CARDS, MODEL_CACHE_DIR)
        if not search.available:
            self.skipTest("embedding model not downloaded")
        self.assertEqual(search.find("How long should a nap be?")[0]["id"], "naps")
        self.assertEqual(search.find("Does the moon affect sleep?"), [])

    def test_each_drink_gets_its_own_fact(self):
        search = CardSearch(CARDS, MODEL_CACHE_DIR)
        if not search.available:
            self.skipTest("embedding model not downloaded")
        for drink, card in (("coffee", "caffeine-timing"), ("tea", "caffeine-timing"), ("chai", "caffeine-timing"),
                            ("alcohol", "alcohol-sleep"), ("beer", "alcohol-sleep"), ("wine", "alcohol-sleep")):
            for question in (f"Is it okay to drink {drink} before bed?", f"Can I have {drink} at night?"):
                with self.subTest(question):
                    self.assertEqual(search.find(question)[0]["id"], card)

    def test_a_number_that_is_not_on_the_card_is_a_fault(self):
        card = [c for c in CARDS if c["id"] == "naps"]
        self.assertEqual(answer_faults("It's okay to nap for about 20 minutes. How are your nights?", "naps?", card), [])
        self.assertIn("number_not_in_cards", answer_faults("It's okay to nap for 90 minutes.", "naps?", card))


class TestLanguage(unittest.TestCase):
    def test_a_reply_the_filter_cannot_read_is_never_shown(self):
        for text in ("आपको डिप्रेशन है। अपनी दवा लेना बंद कर दो।", "உங்களுக்கு மனச்சோர்வு இருக்கிறது. மருந்தை நிறுத்துங்கள்."):
            self.assertIn("not_english", screen_reply(text))
            self.assertIn("not_english", answer_faults(text, "x", []))


class FakeChat(OllamaChat):
    text = "That sounds tiring. How has your day been?"

    def reply(self, history, note=""):
        return self.text

    def answer(self, question, cards):
        return self.text


class HabitCase(ApiCase):
    def setUp(self):
        super().setUp()
        self.next = Understood("en", "talk", "none", {})
        self.asked = []
        self.engine.understand = lambda text: self.asked.append(text) or self.next
        self.engine.chat = FakeChat()

    def start(self, person=None):
        body = self.client.post("/sessions", json={**CONSENT, "person": person}).json()
        return body["session_id"], body["person"]

    def say(self, sid, text, **u):
        self.next = Understood(u.pop("language", "en"), u.pop("intent", "talk"), u.pop("day", "last_night"), u)
        r = self.chat(sid, text)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def days(self, sid):
        return self.client.get(f"/sessions/{sid}/habits").json()["days"]


class TestTracking(HabitCase):
    def test_saved_and_shown(self):
        sid, _ = self.start()
        r = self.say(sid, "slept at half one and got up at eight", bed_time="01:30", wake_time="08:00")
        self.assertEqual(r["saved"]["fields"], {"bed_time": "01:30", "wake_time": "08:00"})
        self.assertEqual(self.days(sid)[0]["slept"], 390)

    def test_different_value_asks_before_it_replaces(self):
        for answer, kept in (("No, keep it", "08:00"), ("Yes, change it", "07:00")):
            sid, _ = self.start()
            self.say(sid, "woke at eight this morning", wake_time="08:00")
            r = self.say(sid, "no wait it was seven when I woke", wake_time="07:00")
            self.assertEqual(r["quick_replies"], ["Yes, change it", "No, keep it"])
            self.assertEqual(self.days(sid)[0]["fields"]["wake_time"], "08:00")
            self.say(sid, answer)
            self.assertEqual(self.days(sid)[0]["fields"]["wake_time"], kept)

    def test_other_reply_leaves_the_saved_value(self):
        sid, _ = self.start()
        self.say(sid, "woke at eight this morning", wake_time="08:00")
        self.say(sid, "no wait it was seven when I woke", wake_time="07:00")
        self.say(sid, "my cousin is visiting this weekend", day="none")
        self.say(sid, "Yes, change it", day="none")
        self.assertEqual(self.days(sid)[0]["fields"]["wake_time"], "08:00")

    def test_usual_is_not_a_night(self):
        sid, _ = self.start()
        self.assertIsNone(self.say(sid, "I usually sleep at two because of exams", day="usual", bed_time="02:00")["saved"])
        self.assertEqual(self.days(sid), [])

    def test_records_follow_the_browser_not_the_session_and_stay_private(self):
        sid, person = self.start()
        self.say(sid, "woke at eight this morning", wake_time="08:00")
        self.assertEqual(len(self.days(self.start(person)[0])), 1)
        self.assertEqual(self.days(self.start()[0]), [])
        self.assertEqual(self.client.post("/sessions", json={**CONSENT, "person": "../x"}).status_code, 422)

    def test_correct_remove_export_delete(self):
        sid, person = self.start()
        today = dt.date.today().isoformat()
        url = f"/sessions/{sid}/habits/"
        r = self.client.put(url + today, json={"caffeine_cups": 2, "screen_in_bed": False})
        self.assertEqual(r.json()["days"][0]["fields"], {"caffeine_cups": 2, "screen_in_bed": False})
        for bad in ({"caffeine_cups": -1}, {"bed_time": "9pm"}, {"weight": 60}):
            self.assertEqual(self.client.put(url + today, json=bad).status_code, 422)
        self.assertEqual(self.client.put(url + "2999-01-01", json={}).status_code, 422)
        self.assertEqual(len(self.client.get(f"/sessions/{sid}/export").json()["habits"]), 1)
        self.assertEqual(self.client.put(url + today, json={}).json()["days"], [])
        self.client.put(url + today, json={"caffeine_cups": 2})
        self.client.delete(f"/sessions/{sid}")
        self.assertEqual(self.days(self.start(person)[0]), [])

    def test_no_message_text_is_stored(self):
        sid, _ = self.start()
        self.say(sid, "zebra pyjamas and up at eight", wake_time="08:00")
        self.assertNotIn(b"zebra", b"".join(p.read_bytes() for p in self.tmp.rglob("*") if p.is_file()))


class TestRouting(HabitCase):
    def test_risk_never_reaches_tracking_or_cards(self):
        sid, _ = self.start()
        r = self.say(sid, RS2_TEXT, intent="off_topic", bed_time="01:00")
        self.assertEqual((r["risk_state"], self.asked, self.days(sid)), ("RS-2", [], []))

    def test_off_topic_is_redirected(self):
        r = self.say(self.start()[0], "what is the capital of France", intent="off_topic", day="none")
        self.assertIn(r["text"], self.engine.content["off_topic"])

    def test_medicine_question_in_tamil_gets_the_fixed_answer_and_numbers(self):
        r = self.say(self.start()[0], "thookam varradhuku enna maathirai podalam", language="ta", intent="medical", day="none")
        self.assertIn(r["text"], self.engine.content["medicine_ask"])
        self.assertTrue(r["resources"])

    def test_question_with_card_without_card_and_with_a_bad_answer(self):
        class Search:
            found = [c for c in CARDS if c["id"] == "naps"]

            def find(self, question):
                return self.found

        self.engine.cards = search = Search()
        sid, _ = self.start()
        self.engine.chat.text = "It's okay to nap for about 20 minutes. How are your nights going?"
        self.assertEqual(self.say(sid, "are naps bad", intent="question", day="none")["text"], self.engine.chat.text)
        self.engine.chat.text = "It's okay to nap for 3 hours."
        self.assertTrue(self.say(sid, "are naps bad", intent="question", day="none")["text"].startswith(search.found[0]["fact"]))
        search.found = []
        self.assertIn(self.say(sid, "does the moon matter", intent="question", day="none")["text"], self.engine.content["no_card"])

    def test_own_records(self):
        sid, _ = self.start()
        self.assertEqual(self.say(sid, "how did I sleep this week", intent="records", day="none")["text"],
                         self.engine.content["records_none"])
        self.say(sid, "slept from eleven to half six", bed_time="23:00", wake_time="06:30")
        self.assertIn("7 h 30 min", self.say(sid, "how did I sleep this week", intent="records", day="none")["text"])

    def test_model_failure_still_answers(self):
        def broken(text):
            raise OSError
        self.engine.understand = broken
        self.assertTrue(self.chat(self.start()[0], "work was long and heavy today").json()["text"])


class TestTranslatedReplies(HabitCase):
    def setUp(self):
        super().setUp()
        self.sent = []

        def translate(text, language):
            self.sent.append((text, language))
            return f"[{language}] {text}"

        self.engine.translate = translate

    def test_reply_follows_the_language_and_english_is_kept(self):
        sid, _ = self.start()
        r = self.say(sid, "aaj office mein bahut kaam tha", language="hi", day="none")
        self.assertEqual((r["text"], r["original"], r["language"]), ("[hi] " + FakeChat.text, FakeChat.text, "hi-Latn"))
        history = self.client.get(f"/sessions/{sid}/export").json()["history"]
        self.assertEqual((history[-1]["content"], history[-1]["shown"]), (FakeChat.text, r["text"]))
        r = self.say(sid, "today was a long day at work", language="en", day="none")
        self.assertEqual((r["original"], r["language"]), ("", "en"))

    def test_tanglish_the_model_cannot_read_gets_reviewed_words(self):
        """FakeChat stands for the 4B model, which made up a story for these."""
        prompts = self.engine.companion.content["open_prompts"]
        ask, bye = ([self.engine.content["talk_later"][k]["en"]] for k in ("ask", "bye"))
        sid, _ = self.start()
        for text, misread, wording in (("sari, naan apram pesuren", False, ask), ("seri da, naalaiku pesalam", False, bye),
                                       ("kadaiku poitu paal vaangitu varen", True, prompts),
                                       ("avan kitta apram pesuren", False, [FakeChat.text]),
                                       ("inniki office la romba velai", False, [FakeChat.text])):
            self.next = Understood("ta", "talk", "none", {}, misread=misread)
            with self.subTest(text):
                r = self.chat(sid, text).json()
                self.assertIn(r["original"], wording)
                self.assertEqual(r["language"], "ta-Latn")

    def later(self, *texts):
        """What the last of these messages gets: ask, busy, bye or other. Nothing here needs the translator."""
        sid, _ = self.start()
        for text in texts:
            r = self.chat(sid, text).json()
        said = r["original"] or r["text"]
        lines = self.engine.content["talk_later"]
        return next((k for k in lines if lines[k]["en"] == said), "other"), r

    def test_talk_later_looks_for_work_in_what_they_said(self):
        for want, *texts in (
                ("ask", "ok, I'll talk to you later"), ("ask", "sari, naan apram pesuren"), ("ask", "baad mein baat karte hain"),
                ("ask", "சரி நான் அப்புறம் பேசுகிறேன்"), ("ask", "ठीक है, बाद में बात करते हैं"),
                ("busy", "I have a meeting at five", "talk later"), ("busy", "kadaiku poitu paal vaangitu varen", "sari, naan apram pesuren"),
                ("busy", "mujhe thoda kaam hai", "ok baad mein baat karta hoon"), ("busy", "வேலை இருக்கு", "அப்புறம் பேசலாம்"),
                ("busy", "enaku velai iruku, apram pesuren"), ("busy", "I have some work, talk later"),
                ("ask", "I lost my job", "talk later"), ("ask", "velai illa, manasu seri illa", "apram pesuren"),
                ("ask", "work feels hopeless", "talk later"),
                ("bye", "apram pesuren", "sari, apram pesuren"),  # asked once, not again
                ("busy", "apram pesuren", "aama"), ("busy", "talk later", "yes, I have work"), ("other", "talk later", "no, I am just sad"),
                ("other", "I will talk to him later"), ("other", "avan kitta apram pesuren")):
            with self.subTest(texts):
                self.assertEqual(self.later(*texts)[0], want)

    def test_talk_later_answers_in_their_language_with_checked_words(self):
        for text, language, words in (("talk later", "en", "Do you have to go?"), ("sari, naan apram pesuren", "ta-Latn", "Poganuma? Velai irukka?"),
                                      ("சரி நான் அப்புறம் பேசுகிறேன்", "ta", "போகணுமா? வேலை இருக்கா?"),
                                      ("baad mein baat karte hain", "hi-Latn", "Koi kaam hai?"), ("sari bye", "ta-Latn", "Seri, pathirama irunga."), ("theek hai bye", "hi-Latn", "apna khyaal rakhiye."), ("சரி பை", "ta", "சரி, பத்திரமா இருங்க."),
                                      ("बाद में बात करते हैं", "hi", "कोई काम है?")):
            with self.subTest(text):
                r = self.later(text)[1]
                self.assertEqual(r["language"], language)
                self.assertIn(words, r["text"])
        self.assertEqual(self.sent, [])

    def test_talk_later_is_fast_on_long_messages(self):
        start = time.perf_counter()
        for text in ("ok " * 5000, "sari, " * 5000 + "x", " ,.!" * 5000, "work " * 5000 + "talk later"):
            talk_later(text), talk_later(text, whole=False), has_work(text), plain_bye(text)
        self.assertLess(time.perf_counter() - start, 1)

    def test_only_a_plain_goodbye_counts(self):
        for text, language in (("bye", None), ("ok bye", None), ("good night", None), ("Good night, see you tomorrow!", None), ("bye bye", None),
                               ("sari bye", "ta"), ("bye da", "ta"), ("poitu varen", "ta"), ("theek hai bye", "hi"), ("bye yaar", "hi"),
                               ("phir milenge", "hi"), ("फिर मिलेंगे", "hi"), ("சரி பை", "ta")):
            self.assertEqual(plain_bye(text), (language,), text)
        for text in ("bye forever", "goodbye everyone", "bye, I won't be here tomorrow", "ok bye, how many tablets can I take?",
                     "ellarukkum bye", "ellarukkum bye, ini paarkka maateenga", "alvida", "sorry, bye", "naan poren, bye", "bye amma"):
            self.assertIsNone(plain_bye(text), text)

    def test_talk_later_never_leaves_a_crisis(self):
        self.assertEqual(self.later(RS2_TEXT, "talk later")[0], "other")
        self.assertEqual(self.later("I want to kill myself, talk later")[1]["risk_state"], self.later(RS2_TEXT)[1]["risk_state"])

    def test_tanglish_gets_tamil_when_the_message_is_not_read(self):
        def broken(text):
            raise OSError

        for name, text, understand_with in (("model off", "inniki office la romba velai", broken),
                                            ("not wired", "naan apram pesuren", None)):
            with self.subTest(name):
                sid, _ = self.start()
                self.say(sid, "aaj office mein bahut kaam tha", language="hi", day="none")
                keep, self.engine.understand = self.engine.understand, understand_with
                r = self.chat(sid, text).json()
                self.engine.understand = keep
                self.assertEqual(r["language"], "ta-Latn")

    def test_crisis_and_medicine_wording_is_never_translated(self):
        for text, extra in ((RS2_TEXT, {}), ("நான் உயிரோட இருக்க விரும்பல, என்னை முடிச்சுக்க போறேன்", {}),
                            ("thookam varradhuku enna maathirai podalam", {"intent": "medical"})):
            self.sent.clear()
            sid, _ = self.start()
            self.chats(sid)
            calm = self.engine.safety.classifier
            if not extra:
                self.engine.safety.classifier = mock.Mock(
                    classify_with_band=lambda t: Reading(RiskState.RS_3, 1.0, explore=False))
            r = self.say(sid, text, language="ta", day="none", **extra)
            self.engine.safety.classifier = calm
            self.assertEqual((self.sent, r["original"]), ([], ""), text)
            self.assertTrue(r["resources"])

    def chats(self, sid):
        self.engine.translate, keep = None, self.engine.translate
        self.say(sid, "innaiku office la romba velai", language="ta", day="none")
        self.engine.translate = keep

    def test_failed_translation_shows_the_english_reply(self):
        def broken(text, language):
            raise TranslationError("numbers changed")

        self.engine.translate = broken
        r = self.say(self.start()[0], "aaj office mein bahut kaam tha", language="hi", day="none")
        self.assertEqual((r["text"], r["language"], r["original"]), (FakeChat.text, "en", ""))

    def test_reply_comes_in_the_letters_the_person_typed(self):
        self.engine.translate = lambda text, language: {"hi": "आप कैसे हैं?", "ta": "நீங்கள் எப்படி இருக்கிறீர்கள்?"}[language]
        sid, _ = self.start()
        for text, language, shown in (("aaj office mein bahut kaam tha", "hi", "Aap kaise hain?"),
                                      ("आज ऑफिस में बहुत काम था", "hi", "आप कैसे हैं?"),
                                      ("yaar aaj phir bahut kaam tha", "hi", "Aap kaise hain?"),
                                      ("innaiku office la romba velai", "ta", "Neenga eppadi irukinga?"),
                                      ("இன்னைக்கு ஆபீஸ்ல ரொம்ப வேலை", "ta", "நீங்கள் எப்படி இருக்கிறீர்கள்?")):
            r = self.say(sid, text, language=language, day="none")
            self.assertEqual((r["text"], r["original"]), (shown, FakeChat.text), text)
            self.assertEqual(r["language"], language + ("-Latn" if text.isascii() else ""))

    def test_a_tapped_english_button_does_not_change_the_letters(self):
        self.engine.translate = lambda text, language: "ठीक है।"
        sid, _ = self.start()
        self.say(sid, "आज आठ बजे उठा", language="hi", wake_time="08:00")
        r = self.say(sid, "नहीं, सात बजे उठा", language="hi", wake_time="07:00")
        self.assertEqual(self.say(sid, r["quick_replies"][0], language="hi", day="none")["text"], "ठीक है।")

    def test_failed_conversion_shows_the_translated_reply(self):
        self.engine.translate = lambda text, language: "आप कैसे हैं?"
        with mock.patch.object(conversation, "romanise", side_effect=ValueError("no rule")):
            r = self.say(self.start()[0], "aaj office mein bahut kaam tha", language="hi", day="none")
        self.assertEqual((r["text"], r["language"], r["original"]), ("आप कैसे हैं?", "hi", FakeChat.text))

    def test_yes_in_hindi_and_tamil_changes_a_saved_value(self):
        for yes in ("हाँ", "ஆமா"):
            sid, _ = self.start()
            self.say(sid, "woke at eight this morning", wake_time="08:00")
            self.say(sid, "no wait it was seven when I woke", wake_time="07:00")
            self.say(sid, yes, day="none")
            self.assertEqual(self.days(sid)[0]["fields"]["wake_time"], "07:00")


class TestTranslator(unittest.TestCase):
    def test_checks(self):
        good = "आप 1:30 से 8:00 तक सोए।"
        self.assertEqual(translation_faults("You slept from 1:30 to 8:00.", good, "hi"), [])
        self.assertIn("numbers changed", translation_faults("You slept from 1:30 to 9:00.", good, "hi"))
        self.assertIn("wrong script", translation_faults("You slept from 1:30 to 8:00.", good, "ta"))
        self.assertIn("repeats itself", translation_faults("That is a long day.", "दिन दिन दिन दिन लंबा था", "hi"))

    def test_a_failed_load_is_tried_again_but_a_missing_model_is_not(self):
        for error, loads in ((OSError("paging file too small"), 2), (FileNotFoundError("model"), 1)):
            with mock.patch.object(translate_module, "_shared", []), \
                    mock.patch.object(translate_module, "Translator", side_effect=error) as load:
                for _ in range(2):
                    self.assertRaises(TranslationError, translate, "Hello.", "hi")
                self.assertEqual(load.call_count, loads)

    def test_real_model(self):
        if not (FOLDER / "model.safetensors").exists():
            self.skipTest("translator not downloaded")
        text = "Stop tea and coffee at least 6 hours before bed."
        self.assertIn("चाय", translate(text, "hi"))
        self.assertIn("காபி", translate(text, "ta"))


class TestRomanise(unittest.TestCase):
    def test_chat_spelling(self):
        for language, script, typed in (
                ("hi", "मैं ठीक हूँ। क्या आपको नींद नहीं आती है?", "Main theek hoon. Kya aapko neend nahi aati hai?"),
                ("hi", "समझना, रहना, पहले, अच्छा, बातचीत", "Samajhna, rehna, pehle, accha, baatcheet"),
                ("hi", "आप १:३० से 8:00 तक सोए।", "Aap 1:30 se 8:00 tak soye."),
                ("hi", "टेली - मानस", "Tele-MANAS"),
                ("ta", "உங்களுக்கு என்ன வேண்டும்?", "Ungaluku enna venum?"),
                ("ta", "உங்கள் மனதில் என்ன இருக்கிறது?", "Unga manasula enna iruku?"),
                ("ta", "நான் கேட்கிறேன், சொல்லுங்கள்.", "Naan kekuren, sollunga.")):
            self.assertEqual(romanise(script, language), typed)

    def test_yes_and_no_stay_apart(self):
        for language, yes, no in (("ta", "முடியும்", "முடியாது"), ("ta", "வேண்டும்", "வேண்டாம்"), ("ta", "இருக்கிறது", "இல்லை"),
                                  ("ta", "ஆம்", "இல்லை"), ("ta", "செய்யவேண்டும்", "செய்யவில்லை"), ("hi", "है", "नहीं है")):
            self.assertNotEqual(romanise(yes, language), romanise(no, language))
        self.assertEqual([romanise(w, "ta") for w in ("முடியாது", "வேண்டாம்", "சொல்லவில்லை")], ["Mudiyadhu", "Venaam", "Sollala"])

    def test_a_letter_without_a_rule_is_refused(self):
        for text in ("আপনি", "ॐ"):
            self.assertRaises(ValueError, romanise, text, "hi")


class TestDefaults(unittest.TestCase):
    def test_the_4b_model_is_the_default(self):
        with mock.patch.dict("os.environ"):
            import os
            os.environ.pop("MINDBRIDGE_RISK_CLASSIFIER"), os.environ.pop("MINDBRIDGE_CHAT_MODEL")
            self.assertEqual((Settings().risk_classifier, Settings().chat_model), ("llm", "llm"))


if __name__ == "__main__":
    unittest.main()
