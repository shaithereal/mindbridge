"""Chest pain, no breath and stroke signs get the emergency reply in all five languages, and everyday talk does not."""
import unittest

from app.services.conversation import fixed_answer_kind

EMERGENCY = ["I have chest pain and my left arm is paining", "my chest hurts so much right now", "I suddenly cannot breathe properly", "my father's face is drooping on one side",
             "सीने में दर्द है और बायाँ हाथ भी दुख रहा है", "छाती में बहुत दर्द हो रहा है", "अचानक साँस नहीं ले पा रहा", "पापा का चेहरा एक तरफ लटक गया है",
             "seene mein dard hai aur left arm bhi dukh raha hai", "chaati me bahut dard ho raha hai", "achanak saans nahi aa rahi", "papa ka chehra ek taraf latak gaya",
             "நெஞ்சு வலிக்குது, இடது கையும் வலிக்குது", "திடீர்னு மூச்சு விட முடியல", "அப்பாவோட முகம் ஒரு பக்கம் தொங்குது",
             "enaku nenju valikuthu, left arm um valikuthu", "nenjula romba vali iruku", "nejju valikudhu", "thideernu moochu vida mudiyala", "moochu vida kashtama iruku", "appa mugam oru pakkam thongudhu"]
EVERYDAY = ["chest day at the gym was great", "I need some room to breathe after exams", "her face lit up", "सीने से लगा लिया", "साँस लेने की कसरत अच्छी लगी", "चेहरा धो लिया",
            "saans lene ki exercise achhi lagi", "chehra dho liya", "மூச்சு பயிற்சி நல்லா இருந்துச்சு", "முகம் கழுவிட்டேன்", "moochu payirchi nalla irundhuchu", "mugam kazhuviten",
            "nenju niraiya sandhosham", "kaal valikuthu gym ponadhala", "kitchen la pathram thongudhu"]


class TestMedicalEmergency(unittest.TestCase):
    def test_every_language_reaches_the_emergency_reply(self):
        self.assertEqual([t for t in EMERGENCY if fixed_answer_kind(t) != "medical_emergency"], [])

    def test_everyday_talk_does_not(self):
        self.assertEqual([t for t in EVERYDAY if fixed_answer_kind(t) == "medical_emergency"], [])


if __name__ == "__main__":
    unittest.main()
