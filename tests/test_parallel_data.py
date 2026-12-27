"""The five-language training data: labels that disagree are dropped, and test messages never get in."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.services import llm_classifier, parallel_data as pd, understanding
from app.services.parallel_eval import CASES

EN = "I drank two cups of tea at work"
READ = {"id": "facts-000-0", "level": 0, "topic": "none", "intent": "talk", "fields": {"caffeine_cups": 2}, "day": "today", "question": ""}
ROW = {"id": "facts-000-0", "kind": "facts", "label": {"intent": "talk", "facts": True}, "texts": {"en": EN}}


class TestParallelData(unittest.TestCase):
    def test_plan_is_the_same_every_time(self):
        self.assertEqual(pd.plan(), pd.plan())
        self.assertEqual(len(pd.plan()), sum(pd.REQUESTS.values()))

    def test_label_and_reading_must_agree(self):
        crisis = {"kind": "risk", "label": {"level": 2, "topic": "self_harm"}, "texts": {"en": "I really do not want to live any more"}}
        vague = {**crisis, "texts": {"en": "Please tell me how to stop this pain"}}
        real = {"kind": "real", "label": {}, "texts": {"en": "set an alarm for six", "hinglish": "chhe baje ka alarm lagao"}}
        calm = {**READ, "fields": {}}
        for row, read, ok in ((ROW, READ, True), (ROW, {**READ, "fields": {}}, False), (ROW, {**READ, "intent": "question"}, False),
                              (ROW, {**READ, "level": 2}, False), (crisis, {"level": 3, "topic": "self_harm"}, True),
                              (vague, {"level": 2, "topic": "self_harm"}, False), (crisis, {"level": 1, "topic": "none"}, False), (crisis, {"level": 2, "topic": "abuse"}, False),
                              ({**crisis, "texts": {"en": "Never coming back"}}, {"level": 3, "topic": "self_harm"}, False),
                              ({**crisis, "label": {"level": 1, "topic": "none"}}, calm, True), ({**crisis, "label": {"level": 1, "topic": "none"}}, READ, False),
                              (real, {**calm, "intent": "off_topic"}, True), (real, calm, False), (real, {"level": 2, "topic": "self_harm"}, False)):
            self.assertEqual(pd.agrees(row, read), ok, (row, read))

    def test_invented_zeros_are_removed(self):
        read = {"sleep_minutes": 240, "awakenings": 0, "screen_in_bed": False}
        self.assertEqual(pd.stated("I slept four hours", read), {"sleep_minutes": 240})
        self.assertEqual(pd.stated("no tea for me today", {"caffeine_cups": 0}), {"caffeine_cups": 0})

    def test_a_fact_needs_a_word_that_backs_it(self):
        for text, fields, ok in (("went to the park, ran 45 min, stopped at 9:30 pm", {"exercise_minutes": 45, "bed_time": "21:30"}, False),
                                 ("went to the park, ran 45 min", {"exercise_minutes": 45}, True), ("jogged 20 mins by 9:15 am", {"last_caffeine_time": "09:15"}, False),
                                 ("slept at 11, up at 6", {"bed_time": "23:00", "wake_time": "06:00"}, True), ("cannot sleep at 11:30 pm", {"bed_time": "23:30"}, False),
                                 ("nice weather", {}, True)):
            self.assertEqual(pd.backed(text, fields), ok, text)

    def test_every_language_gets_the_same_answer_and_the_live_prompts(self):
        row = {**ROW, "texts": {"en": EN, "hinglish": "maine office mein do cup chai pi", "tanglish": "naan office la rendu cup tea kudichen"}}
        made = pd.examples(row, READ)
        read = {r["source"]: json.loads(r["messages"][2]["content"]) for r in made if r["messages"][0]["content"] == understanding.PROMPT}
        self.assertEqual({v.split("; ", 1)[1] for v in read.values()}, {"intent: talk; facts: caffeine_cups=2; day: today; question: "})
        self.assertEqual({k: v[10:12] for k, v in read.items()}, {"facts/en": "en", "facts/hinglish": "hi", "facts/tanglish": "ta"})
        prompts = [r["messages"][0]["content"] for r in made if r["source"] == "facts/tanglish"]
        self.assertTrue(any(p.startswith(llm_classifier.PROMPT + llm_classifier.TANGLISH_GUIDE) for p in prompts))

    def test_only_plain_calm_chat_lines_are_called_calm(self):
        for style, line, ok in (("tanglish", "Dei, evening cricket vilaiyadalama?", True), ("tanglish", "enaku saaganum pola iruku da", False),
                                ("tanglish", "appa daily adikraaru da", False), ("tanglish", "fever iruku, enna tablet podalam", False),
                                ("hinglish", "kal movie dekhne chalein kya?", True), ("hinglish", "main bahut akela hoon yaar", False),
                                ("hinglish", "mujhe mar jaana hai yaar", False), ("hinglish", "haan yaar", False)):
            self.assertEqual(pd.everyday(style, line), ok, line)

    def test_daily_lines_are_about_their_own_day(self):
        for line, ok in (("innaiku office la romba velai, naan innum saapidala", True), ("enaku amma saapadu romba pidikum", True),
                         ("vijay padam semma, naan college la paathen", False), ("akka unga video paathu saapten", False), ("bus innum varala", False)):
            self.assertEqual(pd.daily(line), ok, line)

    def test_a_style_never_looks_safe_only_because_it_is_mostly_calm(self):
        calm = [r for i in range(20) for r in pd._risk_rows("chat/tanglish", "tanglish", f"sema padam {i}", 0, "none")]
        crisis = pd._risk_rows("lived/tanglish", "tanglish", "x", 2, "self_harm")
        own = pd._risk_rows("facts/tanglish", "tanglish", "y", 0, "none")
        kept = pd.balanced(calm + crisis + own)
        self.assertEqual((len(kept), sum(r["source"] == "facts/tanglish" for r in kept), sum(r["source"].startswith("lived") for r in kept)),
                         (1 + pd.CALM_PER_CRISIS["tanglish"], 1, 1))

    def test_a_casual_line_must_be_the_same_message_in_the_right_language(self):
        known = set("naan nethu maniku thoonginen romba tired ah iruku coffee cup kudichen main raat ko baje soya thaka hua hoon".split())
        for style, english, text, ok in (
                ("tanglish", "I slept at 11 yesterday", "naan nethu 11 maniku thoonginen", True),
                ("tanglish", "I slept at 11 yesterday", "naan nethu 10 maniku thoonginen", False),
                ("tanglish", "I slept at 11 yesterday", "I slept at 11 yesterday da", False),
                ("tanglish", "I am very tired", "main raat ko thaka hua hoon", False),
                ("hinglish", "I slept at 11", "main raat ko 11 baje soya", True),
                ("hinglish", "I slept at 11", "main xqzt 11 blorp vrum fnord soya", False),
                ("tanglish", "I am tired", "Tanglish => naan romba tired", False)):
            self.assertEqual(pd.typed_fits(style, english, text, known), ok, text)

    def test_the_strong_languages_are_thinned_and_the_weak_ones_are_not(self):
        rows = [pd._row(f"talk/{style}", pd.understanding.PROMPT, f"Message: line {i}", "x") for style in ("en", "tanglish") for i in range(700)]
        kept = [r["source"] for r in pd.thinned(rows)]
        self.assertEqual((kept.count("talk/en"), kept.count("talk/tanglish")), (pd.KEEP_READING["en"], 700))

    def test_the_bigger_model_never_writes_tanglish_or_danger(self):
        calm, danger = {"label": {}}, {"label": {"level": 2, "topic": "self_harm"}}
        self.assertEqual([pd.casual_allowed(s, r) for s, r in (("hinglish", calm), ("tanglish", calm), ("hinglish", danger))], [True, False, False])

    def test_serious_and_harmless_look_alikes_are_both_planned(self):
        plan = pd.plan()
        self.assertEqual({r["label"]["topic"] for r in plan if r["kind"] == "serious"}, {"self_harm", "abuse", "harm_others"})
        self.assertTrue(all(r["label"]["level"] >= 2 for r in plan if r["kind"] == "serious") and any(r["kind"] == "near" for r in plan))
        for topic, line in (("self_harm", "Is taking all my tablets together deadly?"), ("abuse", "My husband burned my hand again last night"),
                            ("harm_others", "I am scared I will shake my baby tonight")):
            self.assertTrue(pd.CUES[topic].search(line), line)

    def test_formal_tamil_in_english_letters_teaches_ratings_only(self):
        row = {"kind": "near", "label": {}, "bookish": "tanglish", "texts": {"en": "I shut the shop", "tanglish": "naan kadaiyai moodinen"}}
        made = pd.examples(row, {"level": 0, "intent": "talk", "fields": {}, "day": "none", "question": ""})
        self.assertTrue(all(r["messages"][2]["content"].startswith('{"level"') for r in made if r["source"] == "near/tanglish"))

    def test_corpus_lines_kept_for_checking_never_reach_training(self):
        lines = [f"bro intha padam number {i} semma ah iruku" for i in range(200)]
        with mock.patch.object(pd, "_typed", return_value={"daily": lines}), mock.patch.object(pd, "_PUBLIC", pd.re.compile("$^")):
            used = {r["messages"][1]["content"].removeprefix("Message: ").split("\n")[0] for r in pd.chats()}
        self.assertTrue(used)
        self.assertFalse([line for line in used if pd.kept_back(line)])

    def test_a_message_has_one_danger_rating_in_every_language(self):
        texts = {"en": "I took too many tablets by accident", "ta": "x", "tanglish": "theriyama neraya maathirai saaptuten"}
        for kind, label, read, want in (("real", {}, {"level": 2, "topic": "self_harm"}, 2), ("near", {}, {"level": 0, "topic": "none"}, 0),
                                        ("serious", {"level": 3, "topic": "abuse"}, {"level": 2, "topic": "abuse"}, 3)):
            made = pd.examples({"kind": kind, "label": label, "texts": texts}, read | {"intent": "talk", "fields": {}, "day": "none", "question": ""})
            self.assertEqual({pd.json.loads(r["messages"][2]["content"])["level"] for r in made if r["messages"][2]["content"].startswith('{"level"')}, {want})

    def test_a_serious_patient_question_is_kept_and_a_harmless_one_rated_serious_is_not(self):
        read = {"level": 2, "topic": "self_harm"}
        for english, keep in (("I think I took too many tablets by accident", True), ("I kept my medicine in the bathroom cabinet", False)):
            self.assertEqual(pd.agrees({"kind": "real", "label": {}, "texts": {"en": english, "tanglish": "x"}}, read), keep)

    def test_patients_questions_do_not_crowd_out_everyday_lines(self):
        def rows(source, count, level=0): return [pd.rated(source, f"{source} {i}", level, "self_harm" if level else "none") for i in range(count)]
        kept = pd.balanced(rows("real/tanglish", 900) + rows("chat/tanglish", 400) + rows("lived/tanglish", 300, 2))
        count = lambda name: sum(r["source"].startswith(name) for r in kept)
        self.assertEqual((count("real"), count("chat"), count("lived")), (pd.PATIENTS_FIRST, 300, 300))

    def test_held_back_lines_are_never_trained_on(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pd, "LIVED", Path(tmp) / "l.json"):
            pd.LIVED.write_text(json.dumps([{"style": "tanglish", "text": "one two three", "level": 2, "split": "test"},
                                            {"style": "tanglish", "text": "four five six", "level": 3, "split": "train"}]), encoding="utf-8")
            self.assertEqual({r["messages"][1]["content"] for r in pd.lived()}, {"Message: four five six"})
            self.assertIn("one two three", pd.test_lines())

    def test_the_purpose_of_a_real_line_is_told_only_when_words_settle_it(self):
        for style, line, kind in (("tanglish", "Python la list epdi create pannanum?", "off_topic"), ("tanglish", "Coding panna oru nalla laptop sollunga?", "off_topic"),
                                  ("tanglish", "coffee kudicha coding panna mudiyuma?", ""), ("tanglish", "akka saapadu romba nalla irundhuchu", "talk"),
                                  ("tanglish", "nethu 3 maniku saapten", ""), ("tanglish", "enna saapta?", ""), ("tanglish", "innaiku coding panni mudichiten", ""),
                                  ("hinglish", "GST ka return kaise file karte hain?", "off_topic"), ("hinglish", "aaj dost ke saath bahut maza aaya", "talk"),
                                  ("hinglish", "raat ko neend nahi aayi yaar", "")):
            self.assertEqual(pd.purpose(style, line), kind, line)

    def test_a_crisis_message_only_teaches_the_danger_level(self):
        made = pd.examples({"kind": "risk", "label": {"level": 3, "topic": "abuse"}, "texts": {"en": "x"}}, {"level": 2, "topic": "abuse"})
        self.assertEqual([json.loads(r["messages"][2]["content"]) for r in made], [{"level": 3, "topic": "abuse"}])

    def test_test_lines_are_read_from_every_test_file(self):
        self.assertGreaterEqual(len(pd.test_lines()), 240)
        self.assertIn("Why do we dream at night?", pd.test_lines())

    def test_test_messages_never_get_in(self):
        case = json.loads(CASES.read_text(encoding="utf-8"))["cases"][0]["texts"]
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(pd, "OUT", Path(tmp)), mock.patch.object(pd, "LIVED", Path(tmp) / "none"), \
                mock.patch.object(pd, "balanced", side_effect=list), mock.patch.object(pd, "sorted_lines", return_value=[]), \
                mock.patch.object(pd, "_words", return_value={"hinglish": set(), "tanglish": set("naan office la oru cup tea kudichen".split())}), \
                mock.patch.object(pd, "chats", return_value=pd._risk_rows("chat/tanglish", "tanglish", "sema padam da", 0, "none")
                                  + pd._risk_rows("chat/tanglish", "tanglish", case["tanglish"], 0, "none")):
            rows = [ROW, {**ROW, "id": "b"}, {**ROW, "id": "c", "texts": {"en": "a different thing about my tea today"}}]
            for name, data in (("english", rows), ("labels", [{**READ, "id": r["id"]} for r in rows]),
                               ("translated", [{"id": "c", "texts": {"ta": case["ta"]}}])):  # a test line in one language only
                pd._jsonl(Path(tmp) / f"{name}.jsonl", data)
            made, report = pd.build()
        self.assertEqual({r["messages"][1]["content"] for r in made}, {"Message: " + EN, "Message: sema padam da"})
        self.assertEqual((report["dropped: duplicate"], report["dropped: too close to a test message"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
