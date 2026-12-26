"""Meanings of common Tanglish words, given to the 4B model when it sorts a message and when it words a reply.

It cannot read Tamil in English letters: "great food today" got "this sounds very hard". NEVER used by the risk check, which
has its own guarded list (llm_classifier.EVERYDAY). Written by an AI assistant: pending native-speaker review.
"""

from __future__ import annotations

import re

from app.services.llm_classifier import EVERYDAY, TANGLISH


def _pairs(text: str) -> dict[str, str]:
    return dict(pair.split("=") for pair in text.split(";"))


# Tamil only: one of these marks a message as Tanglish.
WORDS = _pairs(
    "kadhal=love;kalyanam=wedding;kuzhandhai=baby;pirandhuchu=was born;pirandhurukku=is born;kudumbam=family;payan=boy;paiyan=boy;"
    "ponnu=girl;magan=son;magal=daughter;kanavan=husband;manaivi=wife;avan=he;avanga=they;ellarukum=everyone;ellarum=everyone;"
    "mazhai=rain;veyil=sun, heat;sudaa=hot;pasikudhu=I am hungry;saapidanum=want to eat;samaicha=that I cooked;samaichen=I cooked;"
    "vaangitom=we bought;vaangiten=I bought;vaanginen=I bought;aayiduchu=is done, has happened;aagiduchu=is done, has happened;"
    "pesa=to talk;pesala=is not talking;maatengran=he refuses;maatengra=she refuses;maatranga=they refuse;maatikiten=I got stuck;"
    "sollita=she said;sollitan=he said;sollitanga=they said;sollu=tell me;paakalaam=can we watch;kekkaren=I am listening to;"
    "nimmadhi=relief;nimmadhiya=relieved;sirichen=I laughed;azhaga=beautiful;azhagu=beauty;marakka=to forget;purinjuka=to understand;"
    "ninaikkiren=I think;theriyala=do not know;chumma=just, for no reason;kaasu=money;panam=money;kadan=debt;udambu=body, health;"
    "sariyilla=not well;naai=dog;poonai=cat;sethupochu=died;veliya=outside;vandhaanga=they came;vilayaadinen=I played;"
    "vilayaadinom=we played;thothutom=we lost the match;thothuten=I lost the match;thoongiten=I slept;thoonginen=I slept;periya=big;chinna=small")
# Also names or words in English or Hindi: explained, but they do not mark a message as Tanglish.
SHARED = _pairs("ava=she;bajji=fried snack;mama=uncle")
PHRASES = [(re.compile(r"\bbore adi\w+", re.I), "I am bored"), (re.compile(r"\byes soll\w+", re.I), "said yes (good news)")]
# Feeling words that decide between a glad and a sorry reply. Whole words, first match wins.
FEELINGS = [(re.compile(pattern), meaning) for pattern, meaning in (
    (r"sem+a", "great (before a bad word: very)"), (r"san[dt]h?os[h]?a?m?\w*|ma[gk]iz?h\w*", "happy"), (r"jolly\w*", "fun"),
    (r"k[ei]d[ae]i?kk?(?:ala\w*|adhu|aadhu)", "did not get"), (r"k[ei]da?i?ch\w*", "got (good news)"), (r"je?y?ich\w*", "won"),
    (r"pu?i?dich\w*", "liked"), (r"pu?i?dik+al\w*", "do not like"), (r"irundh?uch\w*", "was"),
    (r"kash?tam\w*", "hard, suffering"), (r"kavalai\w*", "worry"), (r"so[gh]am\w*", "sad"), (r"azhu\w*|azhudh\w*", "crying"),
    (r"bayam\w*", "fear"), (r"ko[bv]am\w*", "anger"), (r"thani(?:ya|mai)\w*", "alone"), (r"poi?y?i?du?chu|pochu", "lost, gone"),
    (r"ill(?:a|ai|e|aye|ama)", "not, no"), (r"ya+rum", "nobody (with illa)"), (r"mudi(?:yala|la)", "cannot"), (r"mokka\w*", "boring"),
    (r"adi|adi(?:ch|kk?(?!adi|udhu|uthu))\w*", "hit, beating"), (r"thitt\w*", "scolding"), (r"sandai\w*", "fight"))]


def meanings(text: str) -> str:
    """"padam = film; sollu = tell me" for a Tanglish message, "" for any other."""
    text = text.lower()
    phrases = {m[0]: meaning for pattern, meaning in PHRASES for m in pattern.finditer(text)}
    words = re.findall(r"[a-z]+", text)
    if not (phrases or TANGLISH.search(text) or any(w in WORDS for w in words)):
        return ""
    known = dict(phrases)
    for word in words:
        meaning = (next((m for pattern, m in FEELINGS if pattern.fullmatch(word)), None)
                   or WORDS.get(word) or SHARED.get(word) or EVERYDAY.get(word))
        if meaning and not any(word in phrase.split() for phrase in phrases):
            known[word] = meaning
    return "; ".join(f"{w} = {m}" for w, m in known.items())
