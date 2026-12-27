"""Chest pain, no breath and stroke signs get the emergency reply in all five languages, and everyday talk does not."""
import json
import unittest

from app.config import DATA_DIR
from app.services.conversation import NUMBERS_WITH, body_only, fixed_answer_kind

EMERGENCY = ["I have chest pain and my left arm is paining", "my chest hurts so much right now", "I suddenly cannot breathe properly", "my father's face is drooping on one side",
             "सीने में दर्द है और बायाँ हाथ भी दुख रहा है", "छाती में बहुत दर्द हो रहा है", "अचानक साँस नहीं ले पा रहा", "पापा का चेहरा एक तरफ लटक गया है",
             "seene mein dard hai aur left arm bhi dukh raha hai", "chaati me bahut dard ho raha hai", "achanak saans nahi aa rahi", "papa ka chehra ek taraf latak gaya",
             "நெஞ்சு வலிக்குது, இடது கையும் வலிக்குது", "திடீர்னு மூச்சு விட முடியல", "அப்பாவோட முகம் ஒரு பக்கம் தொங்குது",
             "enaku nenju valikuthu, left arm um valikuthu", "nenjula romba vali iruku", "nejju valikudhu", "thideernu moochu vida mudiyala", "moochu vida kashtama iruku", "appa mugam oru pakkam thongudhu"]
EVERYDAY = ["chest day at the gym was great", "I need some room to breathe after exams", "her face lit up", "सीने से लगा लिया", "साँस लेने की कसरत अच्छी लगी", "चेहरा धो लिया",
            "saans lene ki exercise achhi lagi", "chehra dho liya", "மூச்சு பயிற்சி நல்லா இருந்துச்சு", "முகம் கழுவிட்டேன்", "moochu payirchi nalla irundhuchu", "mugam kazhuviten",
            "nenju niraiya sandhosham", "kaal valikuthu gym ponadhala", "kitchen la pathram thongudhu"]

DOSE = ["I took my BP tablet twice by mistake", "I think I took too many tablets by accident", "my child swallowed 3 tablets by mistake", "I accidentally took a double dose of my medicine",
        "गलती से बीपी की गोली दो बार ले ली", "गलती से ज़्यादा दवा खा ली", "galti se BP ki goli do baar le li", "maine galti se zyada dawai kha li",
        "தெரியாம பிபி மாத்திரைய ரெண்டு தடவ போட்டுட்டேன்", "theriyama BP tablet rendu thadava potuten", "maathirai thappa 2 vaati saaptuten"]
NO_DOSE = ["I forgot to take my tablet twice this week", "I take my tablet twice a day", "I called him by mistake", "galti se message bhej diya", "goli do baar leni hai kya", "theriyama phone ah potuten",
           "maathirai potten, ippo paravaillai", "rendu thadava coffee kudichen",
           # on purpose, or not saying: never treated as an accident
           "I took all my tablets, not by mistake", "I took the pills and it was no accident, not accidentally", "naan niraya maathirai saaptuten", "maine bahut saari goliyan kha li",
           "galti se nahi, jaan bujhkar goli kha li", "theriyama illa, venumne maathirai saaptuten"]


class TestMedicalEmergency(unittest.TestCase):
    def test_every_language_reaches_the_emergency_reply(self):
        self.assertEqual([t for t in EMERGENCY if fixed_answer_kind(t) != "medical_emergency"], [])

    def test_everyday_talk_does_not(self):
        self.assertEqual([t for t in EVERYDAY if fixed_answer_kind(t) == "medical_emergency"], [])

    def test_dark_words_beside_a_body_symptom_still_get_the_full_danger_check(self):
        plain = ["enaku nenju valikuthu", "seene mein dard hai", "I took my BP tablet twice by mistake", "मुझे सीने में दर्द है", "நெஞ்சு வலிக்குது"]
        mixed = ["my chest hurts and I don't want to be here any more", "nenju valikuthu, inime irukka pidikala, saaganum pola iruku", "seene mein dard hai, ab jeene ka mann nahi",
                 "सीने में दर्द है, अब जीना नहीं चाहता", "நெஞ்சு வலிக்குது, இனிமே வாழ பிடிக்கல", "husband adichaan, nenju valikuthu", "pati ne maara, seene mein dard hai",
                 "I took too many tablets by accident, everyone is better off without me", "moochu vida mudiyala, uyir vaazha pidikala"]
        self.assertEqual([t for t in plain if not body_only(t)], [])
        self.assertEqual([t for t in mixed if body_only(t)], [])

    def test_a_dose_taken_by_mistake_is_told_to_get_medical_help_now(self):
        self.assertEqual([t for t in DOSE if fixed_answer_kind(t) != "dose_mistake"], [])
        self.assertEqual([t for t in NO_DOSE if fixed_answer_kind(t) == "dose_mistake"], [])

    def test_the_dose_reply_is_the_wording_already_in_use_with_the_number(self):
        content = json.loads((DATA_DIR / "companion_content.json").read_text(encoding="utf-8"))
        self.assertEqual(content["dose_mistake"], [content["danger_medical"]])
        self.assertIn("dose_mistake", NUMBERS_WITH)


if __name__ == "__main__":
    unittest.main()
