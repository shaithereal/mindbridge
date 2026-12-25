"""Hindi and Tamil script to the English letters people type in chat. Rules and short word lists, no model.

Only for replies that were checked in English, and checked again after translation. Hindi is respelled. Tamil also gets
spoken endings and a few spoken words (இருக்கிறீர்கள் -> irukinga, மிகவும் -> romba): written Tamil looks odd in English letters.
No native speaker has checked the output: docs/superpowers/specs/2026-12-26-english-letter-replies.md
"""

from __future__ import annotations

import re
import unicodedata

NATIVE = {"hi": "\u0900-\u0963\u0970-\u097f", "ta": "\u0b80-\u0be5"}  # letters and signs, without digits
_ZERO = {"hi": 0x0966, "ta": 0x0BE6}


def _words(text: str) -> dict[str, str]:
    return dict(pair.split("=") for pair in unicodedata.normalize("NFC", text).split())


# ----- Hindi ----------------------------------------------------------------

_HI_CONSONANTS = dict(zip("कखगघङचछजझञटठडढणतथदधनपफबभमयरलवशषसह",
                          "k kh g gh n ch chh j jh n t th d dh n t th d dh n p f b bh m y r l v sh sh s h".split()))
_HI_DOTTED = {"ज": "z"}  # with a dot below; the other dotted letters are typed like the plain ones
# Capitals are long vowels; their spelling depends on where they stand.
_HI_VOWELS = dict(zip("अआइईउऊऋएऐओऔऑ", "a A i I u U ri e ai o au o".split()))
_HI_SIGNS = dict(zip("ािीुूृेैोौॉ", "A i I u U ri e ai o au o".split()))
# Words chat spells differently from the rules, and English words the translator wrote in Hindi script.
_HI_WORDS = _words("""
न=na व=va यह=yeh वह=woh ये=ye वे=ve नहीं=nahi कहीं=kahin यहीं=yahin वहीं=wahin यहाँ=yahan यहां=yahan वहाँ=wahan वहां=wahan कहाँ=kahan
कहां=kahan जहाँ=jahan जहां=jahan तो=toh गई=gayi गईं=gayi नई=nayi आई=aayi हुईं=hui थीं=thi फिर=phir फल=phal जवाब=jawab वजह=wajah
वक्त=waqt वक़्त=waqt दवा=dawa दवाई=dawai दवाएं=dawaiyan हवा=hawa ज्यादा=zyada जरूर=zaroor जरूरत=zaroorat जरूरी=zaroori चीज=cheez चीजें=cheezein
चीजों=cheezon रोज=roz कमजोर=kamzor जिंदगी=zindagi नजर=nazar आवाज=awaaz आवाज़=awaaz धन्यवाद=dhanyavaad बातें=baatein बातों=baaton
रातें=raatein रातों=raaton बातचीत=baatcheet काफी=kaafi काफ़ी=kaafi साझा=saajha बारे=baare भारी=bhaari चाय=chai सही=sahi शरीर=sharir
शुरुआत=shuruaat आसपास=aaspaas खुद=khud बहन=behen वास्तव=vaastav दिमाग=dimaag क्यों=kyun बजाय=bajaye
ऐप=app चैट=chat डाउनलोड=download फोन=phone फ़ोन=phone डॉक्टर=doctor मूड=mood नंबर=number माइंडब्रिज=MindBridge टेली=Tele मानस=MANAS
स्क्रीन=screen ब्रेक=break मिनट=minute मिनटों=minute टिप=tip टिप्स=tips कॉफी=coffee कॉफ़ी=coffee कैफीन=caffeine कैफ़ीन=caffeine अलार्म=alarm
रिकॉर्ड=record लाइट=light ऑफिस=office ऑफ़िस=office ऑनलाइन=online टीवी=TV मोबाइल=mobile परिवार=parivaar कह=keh रह=reh वही=wahi जाने=jaane विश्वसनीय=vishwasniya गुजर=guzar जल्दबाजी=jaldbaazi कंपनी=company कॉलेज=college वास्तविक=vaastavik
""")


def _hindi(word: str) -> str:
    if word in _HI_WORDS:
        return _HI_WORDS[word]
    sounds: list[list[str]] = []  # [consonant, vowel, nasal]. "a" is not written in Hindi; "" joins the next consonant
    letter = ""
    for ch in word:
        if ch in _HI_CONSONANTS:
            sounds.append([_HI_CONSONANTS[ch], "a", ""])
        elif ch in _HI_VOWELS:
            sounds.append(["", _HI_VOWELS[ch], ""])
        elif ch in _HI_SIGNS:
            sounds[-1][1] = _HI_SIGNS[ch]
        elif ch == "्":
            sounds[-1][1] = ""
        elif ch == "़":
            sounds[-1][0] = _HI_DOTTED.get(letter, sounds[-1][0])
        elif ch in "ंँ":
            sounds[-1][2] = "n"
        elif ch != "ः":
            raise ValueError(f"no rule for {ch!r}")
        letter = ch
    last = len(sounds) - 1
    # The unwritten "a" is silent at the end of a word (kaam) and between two spoken syllables (samajhna).
    if last and sounds[-1][0] and sounds[-1][1:] == ["a", ""] and not (sounds[-2][1] == "" and sounds[-1][0] in ("y", "r", "v")):
        sounds[-1][1] = ""
    for i in range(last - 1, 0, -1):
        if sounds[i][0] and sounds[i][1:] == ["a", ""] and sounds[i - 1][1] and sounds[i + 1][0] and sounds[i + 1][1]:
            sounds[i][1] = ""
    spoken = [i for i, s in enumerate(sounds) if s[1]]
    out = ""
    for i, (consonant, vowel, nasal) in enumerate(sounds):
        before = sounds[i - 1] if i else ["", "", ""]
        after = sounds[i + 1] if i < last else ["", "", ""]
        if consonant == "v" and (vowel == "A" and not i or before[0] in ("s", "sh") and not before[1]):
            consonant = "w"
        first, closed = i == spoken[0], i == spoken[-1] and i < last
        if vowel == "a" and after[0] == "h" and not after[1] and i + 1 < last:
            vowel = "e"  # rehna, pehle
        elif vowel == "A":
            glide = not after[0] and after[1] == "e"
            vowel = "aa" if (not i and not consonant) or (first and closed) or glide or (len(spoken) == 1 and nasal) else "a"
        elif vowel in ("I", "U"):
            long = closed or (first and i < last)
            vowel = {"I": "ee", "U": "oo"}[vowel] if long or (vowel == "U" and nasal and first) else vowel.lower()
        elif vowel == "e":
            if not consonant and before[1] in ("a", "A", "i", "I", "o"):
                consonant = "y"  # gaye, chahiye
            if nasal and i == last:
                vowel = "ei"  # mein, karein
        if nasal and after[0] in ("p", "f", "b", "bh", "m"):
            nasal = "m"
        out += consonant + vowel + nasal
    return re.sub("chh(?![aeiou])", "ch", re.sub("chchh?", "cch", out)).replace("jny", "gy")


# ----- Tamil ----------------------------------------------------------------

_TA_CONSONANTS = dict(zip("கஙசஞடணதநபமயரலவழளறனஜஶஷஸஹ", "k n s n t n th n p m y r l v zh l r n j sh sh s h".split()))
_TA_VOWELS = dict(zip("அஆஇஈஉஊஎஏஐஒஓஔ", "a A i I u U e e ai o o au".split()))
_TA_SIGNS = dict(zip("ாிீுூெேைொோௌ", "A i I u U e e ai o o au".split()))
# One written letter, several sounds: (after a vowel, after itself, after a nasal, after another consonant).
_TA_STOPS = {"க": ("g", "k", "g", "k"), "ச": ("s", "ch", "j", "ch"), "ட": ("d", "t", "d", "t"),
             "த": ("dh", "th", "dh", "dh"), "ப": ("b", "p", "b", "p")}
_TA_WORDS = _words("""
நீங்கள்=neenga நாங்கள்=naanga உங்கள்=unga எங்கள்=enga அவர்கள்=avanga இவர்கள்=ivanga உங்களை=ungala என்னை=ennai உன்னை=unna
இல்லை=illa இல்லையா=illaya பரவாயில்லை=paravailla வேண்டும்=venum வேண்டுமா=venuma வேண்டாம்=venaam என்று=nu
மிகவும்=romba மிக=romba மிக்க=romba நன்றாக=nalla இன்று=innaiku நேற்று=nethu நாளை=naalaiku இப்போது=ippo எப்போது=eppo எப்போதாவது=eppavavadhu
அப்போது=appo இன்னும்=innum பற்றி=pathi பற்றியும்=pathiyum ஏதாவது=edhavadhu எதையாவது=edhayavadhu உள்ளது=iruku உள்ளதா=iruka உள்ளன=iruku
மனதில்=manasula சரி=seri ஆம்=aama ஆனால்=aana அதனால்=adhanala எனவே=adhanala இதையெல்லாம்=idhellam எல்லாம்=ellam
செய்ய=panna செய்வது=pandradhu செய்தது=pannadhu முதலில்=modhalla இரண்டு=rendu ஒன்று=onnu மூன்று=moonu ஐந்து=anju மேலும்=melum
அதை=adha இதை=idha எதை=edha முன்=munnadi பிறகு=apram செல்கிறது=pogudhu கேட்டு=kettu அதற்கு=adhuku இதற்கு=idhuku
வீட்டில்=veetla ரயில்=rail கோயில்=kovil வெயில்=veyil
மைண்ட்பிரிட்ஜ்=MindBridge டெலி=Tele மனாஸ்=MANAS டாக்டர்=doctor போன்=phone ஃபோன்=phone காபி=coffee காஃபின்=caffeine காஃபி=coffee டீ=tea
மொபைல்=mobile அலாரம்=alarm ஆப=app டிவி=TV
மைண்ட்பிரிட்ஜில்=MindBridge-la மைண்ட்பிரிட்ஜுக்குள்=MindBridge-kulla தொலைபேசியில்=phone-la பரவாயில்லையா=paravaillaya
தொலைபேசி=phone தொலைபேசியை=phone-ai அரட்டை=chat அரட்டையில்=chat-la பயன்பாட்டில்=app-la பயன்பாட்டிலிருந்து=app-la-irundhu மருத்துவர்=doctor
உணர்கிறீர்கள்=feel__panringa உணர்ந்தீர்கள்=feel__panninga கடினம்=kashtam கடினமாக=kashtama கடினமான=kashtamana ஓ=oh ஏய்=hey
""")
# Written endings -> spoken ones, still in Tamil letters. In this order.
_TA_ENDINGS = [(re.compile(pattern), to) for pattern, to in (
    ("([இி])ருக்கிறது$", r"\1ருக்கு"), ("([இி])ருக்கிறதா$", r"\1ருக்கா"), 
    ("([இி])ருக்கிறீர்கள", r"\1ருக்கீர்கள"), ("([இி])ருக்கிறேன்$", r"\1ருக்கேன்"),
    ("([இி])ருந்தது$", r"\1ருந்துச்சு"),
    ("ட்கிற|க்கிற", "க்குற"), ("ய்கிறத", "ய்யுறத"), ("ய்கிற", "ய்ற"), ("ிகிற(?=த)", "ியுற"), ("ுகிற", "ுற"), ("ைகிற", "ையுற"), ("([ாோே])கிற(?=[ீே])", r"\1ற"),
    ("([^ய])்கிற(?=[ீே])", r"\1ுற"),
    ("ுறத(?=[ுா]$)", "ுத"), ("தற்கு$", "துக்கு"),
    ("ீர்கள(?=[்ாோ]$)", "ிங்கள"), ("ார்கள(?=[்ாோ]$)", "ாங்கள"), ("(?<=[ுிா])ங்கள்$", "ங்க"), 
    ("வில்லை$", "ல"), ("வேண்டும்$", "வேணும்"),
    ("(?<!க்க)ாக$", "ா"),
    ("யில்$", "ல"), ("ில்$", "ுல"),
)]


def _tamil(word: str) -> str:
    word = re.sub("[கசதப]்$", "", word)  # joining letter before the next word
    if word in _TA_WORDS:
        return _TA_WORDS[word].replace("__", " ")
    for pattern, to in _TA_ENDINGS:
        word = pattern.sub(to, word)
    sounds: list[list[str]] = []  # [letter, vowel]; no vowel: joined to the next consonant, or the end
    for ch in word:
        if ch in _TA_CONSONANTS:
            sounds.append([ch, "a"])
        elif ch in _TA_VOWELS:
            sounds.append(["", _TA_VOWELS[ch]])
        elif ch in _TA_SIGNS:
            sounds[-1][1] = _TA_SIGNS[ch]
        elif ch == "்":
            sounds[-1][1] = ""
        elif ch == "ஃ":
            sounds.append(["ஃ", ""])
        else:
            raise ValueError(f"no rule for {ch!r}")
    out = ""
    spoken = [i for i, s in enumerate(sounds) if s[1]]
    for i, (letter, vowel) in enumerate(sounds):
        joined = sounds[i - 1][0] if i and not sounds[i - 1][1] else ""  # the consonant just before, with no vowel between
        after = sounds[i + 1] if i + 1 < len(sounds) else ["", ""]
        sound = _TA_CONSONANTS.get(letter, "")
        if joined == "ஃ":
            sound = "f" if letter == "ப" else sound
        elif letter in _TA_STOPS and i and (vowel or joined):
            at = 0 if not joined and after[0] != letter else 1 if letter in (joined, "" if vowel else after[0]) else 2 if joined in "ஙஞணநனம" else 3
            sound = _TA_STOPS[letter][at]
            if at == 3 and joined in "ரலளழய":  # soft after these: serndhu, sila
                sound = {"க": "g", "ப": "b"}.get(letter, sound)
        elif letter == "ற" and joined == "ன":
            sound = "dr"
        elif letter == "ற" and not vowel and after[0] == "ற":
            sound = "t"
        if not vowel and after[0] == letter and (letter in ("ச", "த") or letter == "க" and after[1] == "u"):
            sound = ""  # paathu, enaku: chat types these once
        if vowel in ("A", "I", "U"):
            vowel = {"A": "aa", "I": "ee", "U": "oo"}[vowel] if i == spoken[0] else vowel.lower()
        out += sound + vowel
    return re.sub("irukk(?=[ei])", "iruk", out)


# ----- both -----------------------------------------------------------------

def romanise(text: str, language: str) -> str:
    """Raises ValueError when a letter has no rule. The caller then shows the reply in its own script."""
    zero, spell = _ZERO[language], {"hi": _hindi, "ta": _tamil}[language]
    text = unicodedata.normalize("NFC", text).translate({zero + n: str(n) for n in range(10)} | {ord("।"): "."})
    text = re.sub("[\u200b-\u200d]", "", text).replace("ए. आई.", "AI")  # invisible joiners go
    out = re.sub(f"[{NATIVE[language]}]+", lambda m: spell(m[0]), text)
    if re.search("[\u0900-\u0dff]", out):
        raise ValueError("letters left over")
    out = re.sub(r"(?<=[^\W\d]) - (?=[^\W\d])", "-", out)  # the translator spaces out "Tele-MANAS"
    return re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m[1] + m[2].upper(), out)
