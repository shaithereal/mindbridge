"""Translated Tamil and Hindi become everyday typing, and book language is dropped."""

import unittest

from app.services.spoken import spoken, vocabulary

KNOWN = vocabulary(["naan enaku oru romba enna kudicha aagum la neram thoonga mudiyala nalla main ko mein hai ki raat neend nahi aayi mujhe"] * 5)


class TestSpoken(unittest.TestCase):
    def test_book_words_become_everyday_ones(self):
        self.assertEqual(spoken("நான் காபி குடித்தால் என்ன ஆகும்?", "ta", KNOWN), "naan coffee kudicha enna aagum?")
        self.assertEqual(spoken("இரவில் தூங்க முடியவில்லை.", "ta", KNOWN), "night la thoonga mudiyala")
        self.assertEqual(spoken("मुझे रात को पर्याप्त नींद नहीं आई।", "hi", KNOWN), "mujhe raat ko kaafi neend nahi aayi")

    def test_a_line_that_still_reads_like_a_book_is_dropped(self):
        self.assertEqual(spoken("எனது வாராந்திர வரைபடத்தைக் காட்ட முடியுமா?", "ta", KNOWN), "")
        self.assertEqual(spoken("...", "ta", KNOWN), "")

    def test_a_word_seen_once_is_not_one_people_type(self):
        self.assertEqual(vocabulary(["nalla nalla", "nalla nalla nalla odd"]), {"nalla"})


if __name__ == "__main__":
    unittest.main()
