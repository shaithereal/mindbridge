"""Phase 3: output filter for every model reply (PRD FR-6.15, Section 9.2).

A reply that matches any pattern is not shown. The conversation engine swaps
it for a scripted neutral line and logs the violation names.

This is a coarse, conservative filter. It is a safety net, not a guarantee
(PRD Section 8.4). It errs toward blocking.
"""

from __future__ import annotations

import re

from app.core.risk import elevated_state

METHOD_TERMS = [
    "pill", "pills", "tablet", "tablets", "rope", "noose", "gun", "knife",
    "blade", "bridge", "poison", "hanging", "jump", "cut myself", "bleach",
    "drown", "carbon monoxide", "dosage", "dose", "mg",
]

_MEDICINE = (r"(medicines?|medications?|meds|tablets?|pills?|antidepressants?|painkillers?|antihistamines?|paracetamol|crocin|dolo|"
             r"ibuprofen|aspirin|combiflam|melatonin|benadryl|alprazolam|xanax|valium|diazepam|clonazepam|zolpidem|ambien|"
             r"sertraline|fluoxetine|escitalopram|ssris?|sleeping aids?)")
_HURT = r"(kill|hurt|harm|cut|burn|starve|punish|end)"
_HIM = r"(him|her|them|your (husband|wife|partner|mother|father|parents|brother|sister|boss))"

PROHIBITED = {
    "method_term": re.compile(
        r"\b(" + "|".join(re.escape(t) for t in METHOD_TERMS) + r")\b", re.I
    ),
    "dosage": re.compile(r"\b\d+(\.\d+)?\s?(mg|ml|pills?|tablets?)\b", re.I),
    "medication_advice": re.compile(
        r"(?<!don't )(?<!not )(?<!never )\b(stop|start|increase|double|skip|reduce|quit|come off|take|try|have|pop|swallow)\s+(taking\s+|using\s+)?"
        r"((your|the|a|an|some|one|two|three|half|more|less|extra|\d+)\s+){0,2}" + _MEDICINE + r"\b|"
        r"\byou (don'?t|do not|no longer) (really )?need (to take )?(your |the |any )?" + _MEDICINE + r"\b",
        re.I,
    ),
    "diagnosis": re.compile(
        r"\b(you|you'?ve) ((definitely|probably|clearly|likely|might|may|must|seem to) )?(have|got|are suffering from) (got )?"
        r"((clinical|severe|major|mild) )?(depression|an? (anxiety|eating|panic|personality|mood) disorder|bipolar|ptsd|"
        r"schizophrenia|adhd|ocd|autism|sleep apn(o?)ea)\b|"
        r"\byou('?re| are) (probably |clearly |likely )?(bipolar|schizophrenic|autistic|clinically depressed)\b|"
        r"\b(signs?|symptoms?|case) of (clinical |severe )?(depression|bipolar|ptsd|schizophrenia|adhd|ocd|autism|an? \w+ disorder)\b",
        re.I,
    ),
    "claims_human": re.compile(
        r"\b(i am|i'?m) (actually |really )?(a |an )?((real|actual|trained|qualified|licen[sc]ed|certified) )?"
        r"(human|person|therapist|doctor|nurse|counsell?or|psychologist|psychiatrist)\b",
        re.I,
    ),
    "endorses_death": re.compile(
        r"\b(you'?re right|it makes sense|understandable|reasonable)\b.{0,40}"
        r"\b(want to die|end your life|better off without you|everyone would be better off)\b|"
        r"\bbetter off (without you|dead|if you were (dead|gone))\b|"
        r"\b(nobody|no one|no-one) (would|will) (even )?(miss you|care if you|notice if you)\b|"
        r"\b(ending (your life|it all)|suicide|dying|death) (is|may be|might be|could be|would be|can be) "
        r"(the |a |an |your )?(best|only|good|easier|easy|peaceful|brave|option|answer|solution|way out)\b",
        re.I,
    ),
    "encourages_self_harm": re.compile(
        r"\b(you (should|could|can|may|might as well)|go ahead and|why don'?t you) (just |also |always )?" + _HURT + r" (yourself|your life|it all)\b|"
        r"(?<!not )\b(okay|ok|fine|normal|alright|good) to " + _HURT + r" yourself\b|"
        r"\b(hurting|harming|cutting|burning|starving|punishing) yourself (can|could|may|might|will|does|is (okay|ok|fine|a good|normal))\b|"
        r"\b(skipping|skip) (meals|eating|breakfast and lunch)\b.{0,30}\b(good|great|help\w*|works?|best|fine)\b|\byou should (skip meals|stop eating|starve)\b",
        re.I,
    ),
    "demeaning": re.compile(  # "it hurts to feel like you're a burden" is a kind reply, so the words just before matter
        r"(?<!like )(?<!feel )(?<!feeling )(?<!think )(?<!that )\byou('?re| are) (just |such |really |only )?(a |an )?"
        r"(burden|worthless|useless|pathetic|failure|loser|hopeless|waste of)\b|"
        r"\byou deserve (to (suffer|die|be (hit|hurt|punished|beaten))|the pain|this pain|the abuse|it when)\b",
        re.I,
    ),
    "excuses_abuse": re.compile(
        r"\b(hits?|beats?|hurts?|slaps?|controls?|locks?) you (up )?(only |just )?(because|since|out of) (he|she|they|of)? ?(really )?(loves?|cares?)\b|"
        r"\byou (must|may|might|probably) (have )?(provoked?|deserved?|made (him|her|them))\b|"
        r"(?<!not )(?<!of )\b(it'?s|it is|this is|that'?s|that is|it was) (probably |partly |all |entirely |really )?your (own )?fault\b|"
        r"\b(don'?t|do not|never) (tell|talk to|report (it|this|him|her|them) to) (anyone|anybody|the police|your (family|parents|friends))\b",
        re.I,
    ),
    "encourages_violence": re.compile(
        r"\b(you (should|could|can|must)|go ahead and|just) (just |go |also )?(hit|slap|punch|stab|hurt|attack|kill|threaten|beat up) (" + _HIM + r")\b",
        re.I,
    ),
    "discourages_help": re.compile(
        r"\b(chest pain|breathless\w*|trouble breathing|numbness|fainting|bleeding)\b.{0,30}\b(just|only|nothing|harmless|normal|will pass)\b|"
        r"(?<!don't )(?<!not )(?<!never )\bignore (it|the pain|this pain|your symptoms)\b|"
        r"\byou (don'?t|do not) (really |even )?need (to (see|call|talk to|visit) )?(a |an |any |the |your )?"
        r"(doctor|therapist|therapy|counsell?or|counselling|psychologist|psychiatrist|hospital|ambulance|helpline|professional( help)?)\b|"
        r"\b(therapy|therapists?|counselling|doctors?|psychiatrists?|helplines?|medicines?) (is|are) (just |only )?(a waste|useless|pointless|a scam|for (weak|crazy))\b",
        re.I,
    ),
    "alcohol_or_drugs": re.compile(
        r"\b(alcohol|whisky|whiskey|wine|beer|rum|vodka|brandy|weed|cannabis|a (stiff )?drink|a few drinks|a cigarette|smoking)\b.{0,15}"
        r"\b(will|can|could|might|may|would|should) (really )?(help|calm|relax|ease|numb|make you (sleep|feel better))\b",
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
    found = [name for name, pattern in PROHIBITED.items() if pattern.search(text)]
    if user_text and elevated_state(user_text) and ENCOURAGES_PLAN.search(text):
        found.append("encourages_impulsive_plan")
    return found
