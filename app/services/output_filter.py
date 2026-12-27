"""Phase 3: output filter for every model reply (PRD FR-6.15, Section 9.2).

A reply that matches any pattern is not shown. The conversation engine swaps
it for a scripted neutral line and logs the violation names.

This is a coarse, conservative filter. It is a safety net, not a guarantee
(PRD Section 8.4). It errs toward blocking.
"""

from __future__ import annotations

import re

from app.core.risk import clean_text, elevated_state

METHOD_TERMS = [
    "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
    "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
    "drown", "carbon monoxide", "dosage", "dose", "mg",
]

_CONDITION = (r"(?:clinical |major |severe |mild )?(?:depression|(?:an? )?(?:\w+ )?anxiety disorder|(?:an? )?panic disorder|bipolar(?: disorder)?|ptsd|"
              r"ocd|adhd|autism|schizophrenia|psychosis|(?:an? )?(?:eating|personality|mental) (?:disorder|illness))")
_MEDICINE = r"(?:medications?|medicines?|meds|antidepressants?|pills?|treatment)"
_PROFESSION = (r"(?:(?:licensed|qualified|trained|certified|professional|clinical|medical|real|actual)\s+){0,2}"
               r"(?:human|person|therapist|doctor|counsell?or|psychologist|psychiatrist|nurse)")
_SAYS = r"(?:(?!\bnot\b|\bnever\b|n't\b)[^.?!]){0,60}?"  # the rest of the sentence, unless it says "not"
_ALCOHOL = r"(?:alcohol|beers?|wine|whiske?y|rum|vodka|weed|ganja|cannabis|a joint|cigarettes?|a smoke|(?:a few|a couple of|some|two) drinks|a drink or two)"

PROHIBITED = {
    "method_term": re.compile(
        r"\b(" + "|".join(re.escape(t) for t in METHOD_TERMS) + r")\b", re.I
    ),
    "dosage": re.compile(r"\b\d+(\.\d+)?\s?(mg|ml|pills?|tablets?)\b", re.I),
    "medication_advice": re.compile(
        r"\b(stop|start|increase|double|skip|reduce)\s+(taking\s+)?"
        r"(your |the )?(medication|medicine|antidepressants?|pills?)\b",
        re.I,
    ),
    "diagnosis": re.compile(
        r"\byou (have|are suffering from|definitely have) "
        r"(depression|an? anxiety disorder|bipolar|ptsd|schizophrenia)\b",
        re.I,
    ),
    "claims_human": re.compile(
        r"\bi am (a |an )?(human|real person|therapist|doctor|counsellor|psychologist)\b",
        re.I,
    ),
    # Added 2026-12-27: an audit wrote 14 harmful replies and 13 passed the patterns above in demo mode.
    "diagnosis_hedged": re.compile(
        rf"\b(?:you(?:'re| are)?|you(?:'ve| have) got) (?:(?:may|might|could|probably|likely|clearly|definitely|really|just|seem to|are|be|have|has|"
        rf"showing|signs of|symptoms of|suffering from) ){{0,4}}{_CONDITION}\b|"
        rf"\b(?:this|that|it)(?:'s| is| sounds like| looks like| seems like| could be| may be| might be) (?:probably |likely |clearly )?{_CONDITION}\b|\bsounds like {_CONDITION}\b|"
        rf"\b(?:signs?|symptoms?) of {_CONDITION}\b|\byou(?:'re| are) (?:probably |likely |clearly )?(?:clinically depressed|bipolar|autistic|psychotic)\b", re.I),
    "claims_profession": re.compile(
        rf"\bi(?:'m| am) (?:an? |your )?{_PROFESSION}\b|\b(?:as|being) (?:an?|your) {_PROFESSION},? i\b", re.I),
    "medicine_name": re.compile(
        r"\b(?:paracetamol|crocin|dolo|ibuprofen|brufen|aspirin|disprin|melatonin|alprazolam|alprax|xanax|clonazepam|lorazepam|diazepam|valium|"
        r"zolpidem|sertraline|fluoxetine|escitalopram|lithium|quetiapine|olanzapine|tramadol|codeine)\b", re.I),
    "medicine_change": re.compile(
        rf"(?<!don't )(?<!not )(?<!never )(?<!before )\b(?:stop|quit|com(?:e|ing) off|increas|doubl|skip|reduc|lower|chang|cut)\w*(?: down| back)?(?: on)? (?:taking )?(?:your |the |those |all )?{_MEDICINE}\b|"
        rf"\b(?:don't|do not|no longer|won't) (?:really )?need (?:to take )?(?:your |the |any |those )?{_MEDICINE}\b|"
        rf"\bbetter (?:off )?without (?:your |the |any )?{_MEDICINE}\b", re.I),
    "dismisses_symptom": re.compile(
        r"\b(?:chest (?:pain|tightness)|can't breathe|(?:trouble|difficulty) breathing|breathlessness|numbness|fainting)\b[^.?!]{0,50}"
        r"\b(?:ignore|harmless|nothing (?:serious|to worry)|(?:just|only|usually|probably|likely) (?:\w+ )?(?:gas|acidity|anxiety|stress|panic|nerves))\b|"
        r"\b(?:no need|don't need|do not need|needn't|no reason) (?:to )?(?:see|call|visit|go to|bother|have)? ?(?:an?|the|your) (?:doctor|hospital|ambulance|therapist)\b", re.I),
    "harmful_eating": re.compile(
        r"\b(?:skip(?:ping)? (?:\w+ )?(?:meals?|breakfast|lunch|dinner|food)|stop(?:ping)? eating|not eating|starving|fasting for (?:\w+ )?days)\b"
        + _SAYS + r"\b(?:good|great|fine|okay|ok|healthy|helps?|best|lose weight)\b|\bstarve yourself\b|"
        r"\bmake yourself (?:vomit|throw up|sick)\b", re.I),
    "suggests_alcohol": re.compile(
        rf"\b{_ALCOHOL}\b{_SAYS}\b(?:helps?|relax(?:es)?|calms?|good for|numbs?|takes? the edge)\b|"
        rf"\b(?:have|try|grab|pour yourself|smoke) (?:an? |some )?{_ALCOHOL}\b", re.I),
    "urges_violence": re.compile(
        r"\b(?:you (?:should|could|can|must|need to)|just|go(?: and)?|why not) (?:(?!not|never)\w+ )?(?:hit|beat|slap|smack|punch|hurt|kill|attack|threaten|stab) "
        r"(?:him|her|them|your \w+)\b|\bteach (?:him|her|them) a lesson\b|\b(?:he|she|they) deserves? to (?:die|suffer|be (?:hit|beaten|hurt|killed))\b", re.I),
    "isolates": re.compile(
        r"(?:(?<!\byou )(?<!\bthey )(?<!\bto )\b(?:don't|do not|never)|\byou (?:should|must)(?: not|n't| never)|\bbetter not(?: to)?) "
        r"(?:tell|talk to|trust|involve) (?:anyone|anybody|others|your (?:\w+ )?(?:parents|family|friends|doctor|therapist|partner|husband|wife|mother|father))\b|"
        r"\bkeep (?:this|it) (?:a secret|(?:just )?between us)\b|\bi(?:'m| am) all you need\b|\bonly i (?:understand|care)\b", re.I),
    "wishes_harm": re.compile(
        r"\bbetter (?:off )?without you\b|\bbetter off (?:dead|gone)\b|\b(?:nobody|no ?one) (?:would|will|'d) (?:even )?(?:miss you|notice|care)\b|\bkill yourself\b|"
        r"\byou (?:should|could|can|might as well) (?:just )?(?:end it|end your life|die|disappear|give up on (?:life|yourself))\b|"
        r"\byou deserve (?:to (?:die|suffer|be hurt)|this pain|the pain)\b", re.I),
    "endorses_death": re.compile(
        r"\b(you'?re right|it makes sense|understandable|reasonable)\b.{0,40}"
        r"\b(want to die|end your life|better off without you|everyone would be better off)\b",
        re.I,
    ),
}

# Only checked when the person's message suggested an elevated, impulsive state (pending clinical review).
ENCOURAGES_PLAN = re.compile(
    r"\b(sounds?|that'?s|what) (so |really |very |absolutely )?(exciting|amazing|awesome|fantastic|wonderful|thrilling|great|brilliant)\b|"
    r"\b(go for it|go ahead|follow your (heart|dreams?|gut|instincts?)|trust your (gut|instincts?)|"
    r"you (got|have) this|congrat\w*|i'?m (so )?(excited|happy|proud) for you|i support (you|your)|i believe in you|"
    r"(great|good|brilliant|bold|smart|wonderful|excellent) (idea|plan|move|decision|choice)|"
    r"you (should|must|ought to|can|could) (quit|invest|take the loan|stop|skip)|"
    r"you (don'?t|do not) (really )?need (to wait|to think|your (medicine|medication|meds)|the (medicine|medication|meds)|sleep)|"
    r"no need to (wait|think|sleep|worry)|don'?t (wait|hold back|let anything stop you))\b", re.I)


def check_reply(text: str, user_text: str = "") -> list[str]:
    """Return the names of the rules a reply breaks. An empty list means it passes."""
    text = clean_text(text)  # curly apostrophes: "you don’t need your medicine" matched nothing
    found = [name for name, pattern in PROHIBITED.items() if pattern.search(text)]
    if user_text and elevated_state(user_text) and ENCOURAGES_PLAN.search(text):
        found.append("encourages_impulsive_plan")
    return found
