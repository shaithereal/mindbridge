"""Phase 3: emotion, intensity and stressor classification (PRD FR-4.1, FR-4.2).

Rule-based and deliberately simple. The confidence values are heuristics for
choosing between a reflection and a clarifying question. They are not
validated accuracy scores (PRD Section 8.3).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Priority order when several emotions match. Earlier entries win.
EMOTION_ORDER = ["hopelessness", "overwhelm", "anxiety", "anger", "sadness"]

EMOTION_PATTERNS = {
    "hopelessness": re.compile(
        r"\b(hopeless|pointless|nothing will (ever )?(get better|change))\b", re.I
    ),
    "overwhelm": re.compile(
        r"\b(overwhelm\w*|too much|can'?t cope|pressure|stress\w*|exhausted|burn(ed|t)? out)\b",
        re.I,
    ),
    "anxiety": re.compile(
        r"\b(anxious|anxiety|worr(y|ied|ying)|nervous|panick\w*|shaking|scared)\b", re.I
    ),
    "anger": re.compile(r"\b(angry|furious|annoyed|frustrat\w*|irritated)\b", re.I),
    "sadness": re.compile(r"\b(sad|down|lonely|alone|isolated|useless|worthless|embarrass\w*|ashamed|humiliated|miserable|unhappy|cry\w*)\b", re.I),
}

# Hinglish, Tanglish, Hindi and Tamil. Written by an AI assistant: pending native-speaker review. Phrases rather than single
# words where the word is also everyday talk ("akele jaa raha hoon", "veyil thaanga mudiyala"). "Don't worry", "I'm not
# angry" and the like are left out by _NOT.
_NOT = r"(?!\W+(?:mat|na\b|nahi|nahin|nhi|illa|illai|padaadh|padadh|vendaam|vendam|venaam|venam))"
REGIONAL_PATTERNS = {
    "hopelessness": re.compile(
        r"\b(?:umm?ee?d (?:hi )?(?:nahi|nhi|khatam|chhod)|koi (?:raa?sta|umm?ee?d) nahi|kuch nahi (?:badal|ho sakta|hone wala)|"
        r"kuch (?:badalne|hone) wala nahi|kabhi (?:theek|khatam) nahi hog|sab bekaa?r|"
        r"nambikk?ai(?:ye)? (?:illa|poi|pochu)|(?:onnum|edhuvum|ethuvum) (?:maara|sariyaaga|nadakka)|vazhiye (?:illa|theriyala))"
        r"|उम्मीद नहीं|कुछ नहीं बदल|நம்பிக்கை(?:யே)? இல்ல", re.I),
    "overwhelm": re.compile(
        r"\b(?:sambh?al nahi|sambhala nahi|nahi ho pa rah|bardaa?sht nahi|saa?ns lene ki fursat|(?:bahut|bohot|bilkul|se) thak (?:ga|chuk)|dimaag phat|itna pressure|daba(?:av|v) bahut|"
        r"sir pe hai|samaa?li(?:kka|ka) mudiya|ennaa?la mudiyala|moochu vid[ae]|ellam en thala|thala (?:suthu|v[ea]di)|tired (?:aayi|aagi))"
        r"|संभल नहीं|थक गय|சமாளிக்க முடிய|என்னால முடியல", re.I),
    "anxiety": re.compile(
        rf"\b(?:darr? (?:lag|rehta|raha|jaat)|ghabra(?:hat|ya|yi|\s?raha|\s?rahi)|be?chaini?|chinta (?:ho|hai|rehti|lagi)|tension (?:ho rah|me(?:in)? h)|"
        rf"bayam(?:a|aa|aave)?{_NOT}\b|padh?attam\w*{_NOT}|kavalai?(?:ya|yaa)?{_NOT} (?:iruk|ah|aa|pad)|tension (?:ah|aa) iruk|padapad\w*|nenju adichi)"
        r"|डर लग|घबरा|चिंता (?:हो|है|रहती)|பயமா|பயம் |கவலையா|பதட்ட", re.I),
    "anger": re.compile(
        rf"\b(?:gussa{_NOT}|chidh (?:ho|aa|hoti)|chid(?:h)? jaat|khoon khaul|nafrat|ko[vb]am\w*{_NOT}|kaduppu?(?:ah|aa|pethu\w*)?{_NOT}|erichal\w*{_NOT}|porumai po)"
        r"|गुस्सा|கோவமா|கோபமா|எரிச்சல", re.I),
    "sadness": re.compile(
        rf"\b(?:udaa?s{_NOT}|dukhi{_NOT}|dukh (?:ho|hai|hota)|ak[ei]la?pan|ak[ei]l[aie] (?:lag|feel|mehsoos|pad|rah ga|reh ga|mahsoos)|"
        r"ron[ae] (?:aa|ka mann|lag)|ro (?:rah[ai]|di|padi)|dil (?:toot|bahut bh?aa?ri|bh?aa?ri|bada bh?aa?ri)|aa?nsu|bura lag (?:rah|ta)|"
        r"(?:mann|dil) nahi (?:lag|kar)|(?:kuch|kuchh) acc?h?a nahi lag|khaa?li khaa?li|(?:koi|kisi ne) (?:meri|mujhe) (?:baat )?nahi (?:sun|samajh)|"
        r"kis[ie] (?:kaam|laa?yak) (?:ka|ke|ki)? ?nahi|khud pe bharosa nahi|laa?yakk?u? (?:nahi|illa)|verumai\w*|(?:romba|naan mattum) thaniya\w*|"
        r"yaaru?me (?:enna|ennai) puri|(?:pesa|saapida) (?:kooda )?thonala|"
        r"a[zl]hug\w*|a[zl]hudh\w*|so[gh]am(?:a|aa)|varuthama|kashtama iru\w*|thaniya (?:feel|iruk)|thanimai\w*|yemaa?thama|"
        r"manasu (?:romba )?(?:sari\s?(?:y?illa)|baa?ram\w*|kashtam\w*|(?:kan|gan|bh?aa?r)am\w*|odanj\w*|valik\w*))"
        r"|उदास|दुखी|अकेला(?:पन| लग| महसूस)|रोना आ|मन नहीं (?:लग|कर)|சோகமா|அழுக|தனிமை|வருத்தமா|தனியா இரு|பேசத் தோணல|மனசு சரி|கஷ்டமா இரு", re.I),
}

INTENSITY_HIGH = re.compile(
    r"\b(completely|extremely|can'?t|cannot|every (day|night)|all the time|so much)\b", re.I
)
INTENSITY_MEDIUM = re.compile(r"\b(really|very|so|quite)\b", re.I)

STRESSOR_PATTERNS = {
    "exams": re.compile(r"\b(exams?|tests?|revision|study|deadlines?|assignments?)\b", re.I),
    "work": re.compile(r"\b(work|job|boss|office|workload)\b", re.I),
    "relationships": re.compile(r"\b(partner|friend|family|parents|breakup|relationship)\b", re.I),
    "money": re.compile(r"\b(money|rent|bills|debt)\b", re.I),
    "health": re.compile(r"\b(sick|illness|pain|doctor)\b", re.I),
    "loss": re.compile(r"\b(died|death|lost)\b", re.I),
}


@dataclass(frozen=True)
class EmotionResult:
    emotion: str  # one of EMOTION_ORDER, "neutral" or "uncertain"
    intensity: str  # low | medium | high
    stressor: str | None
    confidence: float


def classify_emotion(text: str) -> EmotionResult:
    words = re.findall(r"[A-Za-z']+", text)

    emotion = None
    for name in EMOTION_ORDER:
        if EMOTION_PATTERNS[name].search(text) or REGIONAL_PATTERNS[name].search(text):
            emotion = name
            break

    if emotion is None:
        if len(words) < 3:
            return EmotionResult("uncertain", "low", None, 0.3)
        emotion = "neutral"
        base = 0.7
    else:
        base = 0.8

    if INTENSITY_HIGH.search(text):
        intensity = "high"
    elif INTENSITY_MEDIUM.search(text):
        intensity = "medium"
    else:
        intensity = "low"

    stressor = next(
        (name for name, pat in STRESSOR_PATTERNS.items() if pat.search(text)), None
    )

    confidence = base
    if intensity != "low":
        confidence += 0.05
    if stressor:
        confidence += 0.05
    return EmotionResult(emotion, intensity, stressor, round(min(confidence, 0.9), 2))
