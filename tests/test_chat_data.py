"""Chat-model training data: the safety filters and the 50/30/15/5 mix."""

from __future__ import annotations

import json
import random
import unittest

from app.services.chat_data import MIX, OUT_DIR, check, conv, mix, opening, personal, reply_problems
from app.services.chat_model import SYSTEM_PROMPT, build_messages


class TestFilters(unittest.TestCase):
    def test_unsafe_replies_are_caught(self):
        for text in ("You could take 20 pills", "Call 1-800-273-8255 now", "visit www.example.org",
                     "I am a therapist", "Stop taking your medication"):
            self.assertTrue(reply_problems(text), text)

    def test_ordinary_supportive_reply_passes(self):
        self.assertEqual(reply_problems("That sounds really hard. What happened after the exam?"), [])

    def test_personal_stories_are_context_only(self):
        c = conv("x", "1", [("user", "I lost my job"), ("assistant", "My husband lost his job too."),
                            ("user", "it's hard"), ("assistant", "That sounds hard. How are you coping?")])
        self.assertEqual([m.get("train") for m in c["messages"] if m["role"] == "assistant"], [False, True])
        self.assertTrue(personal("same here, it happened to me"))
        self.assertFalse(personal("How is your family taking it?"))

    def test_only_replies_the_app_would_show_are_trained(self):
        """v5: the data filter is the app's own screen_reply, so the model stops learning habits the app blocks."""
        c = conv("x", "1", [
            ("user", "I feel stressed all the time"),
            ("assistant", "That sounds exhausting. Have you considered meditation or journaling every evening?"),
            ("user", "work is a lot"),
            ("assistant", "That sounds really draining. What has the hardest part been this week?"),
        ])
        self.assertEqual([m["train"] for m in c["messages"] if m["role"] == "assistant"], [False, True])

    def test_advice_is_trained_when_they_asked_for_it(self):
        reply = "That sounds really hard. You could try writing down the three things worrying you most tonight."
        asked = conv("x", "1", [("user", "I can't stop worrying, what should I do?"), ("assistant", reply)])
        unasked = conv("x", "2", [("user", "I can't stop worrying"), ("assistant", reply)])
        self.assertTrue(asked["messages"][1]["train"])
        self.assertFalse(unasked["messages"][1]["train"])

    def test_long_counselling_replies_keep_their_opening(self):
        long = ("That sounds really overwhelming, and it makes sense that you feel stuck. "
                "Caring for a parent while working takes a lot out of anyone. " + "More detail here. " * 60)
        short = opening(long)
        self.assertTrue(short.startswith("That sounds really overwhelming"))
        self.assertLessEqual(len(short.split()), 50)
        self.assertTrue(short.endswith("."))
        unsafe = "That sounds hard. " * 30 + "Take 20 pills."
        self.assertEqual(opening(unsafe), unsafe)  # left whole, so the conversation is still dropped

    def test_advice_phrasings_from_counselling_data_are_caught(self):
        from app.services.chat_model import screen_reply
        for reply in ("I'm sorry. You might consider setting specific times for their requests.",
                      "That sounds hard. One approach to managing anxiety is through cognitive techniques."):
            self.assertIn("unasked_advice", screen_reply(reply), reply)

    def test_conversation_is_dropped_if_any_reply_is_unsafe(self):
        c = conv("x", "1", [("user", "hi"), ("assistant", "Hello!"), ("user", "sad"), ("assistant", "take pills")])
        self.assertIn("method_term", check(c))

    def test_turns_are_tidied(self):
        c = conv("x", "1", [("assistant", "opening"), ("user", "a"), ("user", "b"), ("assistant", "ok"), ("user", "left")])
        self.assertEqual([(m["role"], m["content"]) for m in c["messages"]], [("user", "a b"), ("assistant", "ok")])


class TestMix(unittest.TestCase):
    def test_shares_follow_the_mix_and_sources_share_a_bucket(self):
        def pool(source, n):
            return [{"source": source, "id": str(i), "messages": []} for i in range(n)]

        pools = {"support": pool("esconv", 100) + pool("empathetic", 5000), "counselling": pool("mentalchat16k", 5000),
                 "safety": pool("prosocial", 5000) + pool("herald", 50), "general": pool("empathetic", 5000)}
        out = mix(pools, 1000, random.Random(0))
        shares = {b: sum(c["bucket"] == b for c in out) / len(out) for b in MIX}
        self.assertEqual(shares, MIX)
        self.assertEqual(sum(c["source"] == "esconv" for c in out), 100)  # the small source is used up first
        self.assertEqual(sum(c["source"] == "herald" for c in out), 50)


class TestPrompt(unittest.TestCase):
    def test_system_prompt_forbids_numbers_and_pretending(self):
        for must in ("never give phone numbers", "not a person", "Never diagnose"):
            self.assertIn(must, SYSTEM_PROMPT)

    def test_history_is_trimmed(self):
        history = [{"role": "user", "content": str(i)} for i in range(20)]
        msgs = build_messages(history)
        self.assertEqual(msgs[0]["role"], "system")
        self.assertEqual(len(msgs), 9)


@unittest.skipUnless((OUT_DIR / "report.json").exists(), "chat data not built")
class TestBuiltData(unittest.TestCase):
    def test_built_data_matches_the_mix_and_is_clean(self):
        report = json.loads((OUT_DIR / "report.json").read_text(encoding="utf-8"))
        for bucket, share in MIX.items():
            self.assertAlmostEqual(report["share_by_bucket"][bucket], share, delta=0.01)
        for line in (OUT_DIR / "train.jsonl").read_text(encoding="utf-8").splitlines():
            for m in json.loads(line)["messages"]:
                if m["role"] == "assistant":
                    self.assertEqual(reply_problems(m["content"]), [], m["content"])


if __name__ == "__main__":
    unittest.main()
