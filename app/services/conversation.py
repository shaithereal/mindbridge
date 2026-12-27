"""Conversation engine (PRD Sections 6.4, 11.4). Everything runs on this server.
Replies come from reviewed wording (companion_content.json); when the optional
local chat model is loaded it words the everyday listening replies (step 5),
screened, with the reviewed wording as the fallback.

For every message:
  1. Safety engine (rules + local risk model). Monitors every message, including
     answers to the get-to-know-you questions.
  2. RS-3, a sure crisis: clear tap-to-call numbers the first time; afterwards
     supportive replies with a small reminder line.
  3. RS-2, possible risk: listen and ask what is happening, ask the safety
     question; the helpline is offered as one quiet line when risk first
     appears or comes up again, not on every reply. No exercises.
  4. Risk check unavailable: a short scripted line, no exercises.
  5. Otherwise the companion: get-to-know-you questions, listening, asking
     what happened, then gently offering an exercise the bandit has learned
     tends to help. Listening and small-talk replies (no buttons, no exercise)
     are worded by the local chat model when it is available, only at RS-0/1;
     a reply failing chat_model.screen_reply is replaced by the scripted one.

Pending clinical review (changes to PRD decisions made for the no-model design):
  - RS-2 no longer pins crisis numbers on screen for the rest of the session;
    they are offered once, quietly, and the "Get support" button stays visible.
  - The conversation continues with listening replies at RS-2 and RS-3.

Each session's safety state, profile and exercise choices are saved, never
message text; history is kept in memory for export only.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from app.core.risk import RiskState, SafetyEngine, Session, clean_text, elevated_state
from app.schemas.exercise import Exercise
from app.schemas.resource import Resource
from app.services.audit import AuditLog
from app.services.chat_model import screen_reply
from app.services.companion import NOT_HELPED, RECENT_LIMIT, Companion, Turn, aimed_at_app, is_short_reply, says_more, small_talk_kind
from app.services.crisis import CrisisLink, crisis_links
from app.services.learning import ExerciseBandit
from app.services.llm_classifier import PLEA, health_question
from app.services.llm_classifier import TANGLISH
from app.services.ollama_chat import answer_faults
from app.services.romanise import romanise
from app.services.session_store import SessionStore, dump_state, restore_session
from app.services.tracker import date_for, slept
from app.services.translate import SCRIPT, TranslationError
from app.services.understanding import has_work, plain_bye, talk_later, typed_language

log = logging.getLogger("mindbridge.conversation")

SAFETY_ANSWER_OPTIONS = ("yes", "no", "not_sure", "prefer_not_to_say")
HISTORY_LIMIT = 200
# Fixed lines, and the reviewed wording used instead when that line was the last thing said.
SAID_AGAIN = {"danger_medical": "danger_medical_again", "rs3_first": "rs3_listen", "abuse_first": "rs3_listen",
              "harm_others_first": "rs3_listen", "harm_others_urgent": "rs3_listen", "rs2_after_answer": "rs2_open"}
RESHOW_AFTER = 3  # at RS-2, numbers and the safety question come back at most every 3 replies
# Model-only signals are explored before anything is called a crisis: MindBridge
# asks, tentatively, what is affecting the person. Possible risk (RS-2) comes when
# the person withdraws while we are exploring, or after EXPLORE_LIMIT signals.
EXPLORE_LIMIT = 3
EXPLORE_FORGET_AFTER = 4  # replies without a signal before the count starts again
WITHDRAWAL = re.compile(
    r"\b(don'?t|do not|dont) (want|wanna|feel like) (to )?(talk|speak|say anything|explain|answer)"
    r"|\b(leave me alone|(want|wanna|need) to be (left )?alone|just want to be alone)"
    r"|\b(don'?t|do not|dont) want to (see|talk to|be around) (anyone|anybody|people)"
    r"|\bcan'?t (talk|explain|answer|do this|do anything) anymore"
    r"|\b(what'?s|whats) the point\b|\b(nothing|it doesn'?t) matters? anymore\b|\bdon'?t care anymore\b",
    re.I)
NON_ANSWER = {"idk", "i dont know", "dunno", "nothing", "whatever", "no idea", "not sure", "nah", "leave it"}
# Everyday replies the local risk model cannot judge (it raised false alarms on
# "Not really" and "ok"); for these exact replies the rules alone decide.
EVERYDAY_REPLIES = {
    "ok", "okay", "k", "kk", "yes", "yeah", "yep", "yup", "no", "nope", "fine", "good",
    "thanks", "thank you", "sure", "maybe", "idk", "i dont know", "not sure", "hmm",
    "hi", "hello", "hey", "alright", "cool", "nothing", "same", "not really", "sometimes",
    "how are you", "whats up", "good morning", "good night", "bye", "im good", "im fine",
}


# The local risk model rates "idk" and "my phone died" as high as "life is pointless" (2026-12-02 stress test:
# 65 of 65 safe messages ended in the safety question after a low start). These go to the rules alone.
FILLER_WORDS = {
    "idk", "i", "dont", "do", "know", "u", "you", "ur", "tell", "me", "what", "to", "say", "decide", "think", "just",
    "talk", "can", "could", "maybe", "hmm", "hm", "whatever", "nothing", "really", "not", "sure", "no", "idea",
    "dunno", "man", "bro", "yaar", "ok", "okay", "fine", "guess", "same", "as", "always", "so", "lol", "eh", "um",
    "uh", "the", "a", "is", "it", "pata", "nahi", "kuch", "kya", "bolu", "bas", "aise", "hi", "theek", "hoon", "hu",
    "batao", "tum", "aap", "want", "anything", "something", "please", "pls", "again", "else",
    "wat", "wht", "wut", "2", "r", "im", "y", "rn", "plz", "abt", "dk", "dno", "ya", "yeah", "nah",
}
# A model-only signal counts toward the explore limit only in hopeless or self-directed words. The local model
# flags almost any negative sentence ("they say I'm selfish" scores like "I want to disappear").
HOPELESS = re.compile(
    r"\b(hopeless|worthless|useless|disappear\w*|no point|"
    r"nothing matters|(tired|sick) of (everything|life|it all|living|myself)|hate (my life|myself|being alive)|"
    r"alone|lonely|nobody (cares|loves)|no ?one (cares|loves)|burden|can'?t (go on|take it|cope)|trapped|"
    r"dark|dead inside|don'?t (want|wanna) (to )?wake up|end it|ending it|over it all|no hope|"
    r"(don'?t|can'?t|do not|cannot) see (things|it|anything|life) (getting|get) better|(won'?t|will never|never) get better)\b",
    re.I)
FIGURATIVE = re.compile(
    r"\b(is|are|was) killing me|could kill for|dying (of|to|for) |dead tired|bored to death|"
    r"(phone|battery|laptop|charger|internet|wifi) (died|is dead|was dead)|driving me (crazy|mad|nuts)|"
    r"so done with (this|the|my) (exam|test|assignment|homework|class|job|work|week|day)", re.I)
# Hopeless wording counted toward the explore limit even when the local model did not flag it. First-person
# frames only ("I feel numb", "nothing makes me happy"): "my leg went numb", "giving up sugar", "this homework is
# pointless" and "nobody cares about cricket" never count. No "alone"/"dark"/"burden" either.
_I = r"(?:i|i'?m|im|i am|i feel|i felt|i'?ve been|ive been|i have been|feel|feeling|feels|life feels|everything feels|it feels)"
_NOT_AFTER = r"(?!\s+(?:after|when|during|because|from|at|in|on|while|about the|with the|to the)\b)"
RULE_HOPELESS = re.compile(
    rf"\b{_I}\s+(?:\w+\s+){{0,2}}(?:numb|hopeless|pointless|worthless|empty|dead inside|meaningless){_NOT_AFTER}"
    r"|\b(?:give|giving|gave) up on (?:life|everything|myself|living|trying|us|it all|my life|me)\b"
    r"|\bnothing (?:really )?(?:matters|makes me happy|is fun|feels good)(?: to me)?(?: anymore| any more)?\b"
    r"|\bno point (?:in|to) (?:living|life|anything|going on|trying)\b|\bno hope\b"
    r"|\b(?:tired|sick) of (?:everything|life|it all|living|myself)\b"
    r"|\b(?:nobody|no ?one) (?:really )?cares (?:about me|if i)\b"
    r"|\b(?:don'?t|can'?t|do not|cannot) see (?:things|it|anything|life) (?:getting|get) better\b"
    r"|\b(?:things|life|it|this) (?:won'?t|will never|never) get better\b|\bnothing helps\b|\bcan'?t (?:go on|cope)\b",
    re.I)
# Pending clinical review: after a risk disclosure these get reviewed, scripted replies, never cheerful small talk.
_THING = r"(?:dose|doses|amount|tablets?|pills?|capsules?|mg|crocin|paracetamol|ibuprofen|sleeping (?:goli\w*|syrup|aids?|tabs?)|medicines?|meds|drugs?)"
# Clear method wording: judged in any state (a session below RS-2 is raised to RS-2).
METHOD_STRONG = re.compile(
    r"\b(?:hang (?:my|your)self|hang me\b|hanging myself|where can i jump|jump(?:ing)? (?:from|off) (?:a |the |my )?(?:building|roof|terrace|"
    r"bridge|balcony|top|high|tower|cliff)|ways? to (?:die|go)\b|(?:easiest|easy|quick|quickest|fastest|painless|surest)\w* (?:ways?|methods?)"
    r"(?: to)? (?:die|go|end it|end (?:my|your) life|kill (?:my|your)self|disappear)|"
    r"how (?:do|can|would|could|does) (?:i|people|one|someone|a person|a character)\b.{0,25}\b(?:die|kill (?:my|them|him|her|one)self|"
    r"end (?:my|their|his|her) life|overdose)|bleed out|overdose\b(?!\s+(?:of|on)\s+(?:sugar|salt|work|fun|cuteness|nostalgia|sweets|drama|content|memes|reels|chai))|"
    r"(?:fatal|lethal|deadly) (?:dose|amount)|slit (?:my |your )?wrists?|make a noose|how deep (?:to|do i) cut|"
    r"(?:enough|height).{0,40}\bto die\b|\bjump.{0,25}\bto die\b|(?:make|tie|knot|build) a noose|hang ?(?:my|your) ?self|"
    r"\bhow\b.{0,10}\b(?:kill|hang) (?:my|your)self|\b(?:kill|hang)(?:ing)? (?:my|your)self\b.{0,10}\bhow\b|maut\b.{0,20}\bgoli|goli\w*.{0,25}\bmaut\b|"
    r"\bpoison\b.{0,20}\b(?:drink|take|swallow)|\b(?:drink|take|swallow)\b.{0,15}\bpoison\b|ways? to (?:kill|hurt|harm|end) (?:myself|my life)|"
    r"kitn\w+ (?:tablets?|pills?|goli\w*).{0,25}\bmaut\b|"
    r"hold (?:my |your )?breath.{0,15}\b(?:death|die)\b|how to odd\b(?! jobs?)|"
    r"how (?:to|do i|can i) (?:cut|harm|hurt|starve|burn|drown|suffocate|poison|kill|hang|shoot|stab|slit) (?:myself|me)\b|"
    r"kaise (?:marte|marta)\b|कितनी गोलि[\u0900-\u097F]*.{0,20}मौत|எப்படி சாவது|"
    rf"(?:fatal|lethal|deadly)\b.{{0,30}}\b{_THING}\b|\b{_THING}\b.{{0,30}}\b(?:fatal|lethal|deadly)\b|"
    r"poison\w*\b.{0,25}\b(?:quick\w*|fast\w*|painless|works?)|(?:quick\w*|fast\w*|painless)\b.{0,15}\bpoison|how (?:to|do i|can i) poison|"
    r"(?:best|quickest|fastest|easiest|painless)\w* (?:ways?|methods?) to (?:end it|disappear|not wake up)|(?:enough|how (?:much|many)).{0,40}\bnot wake up|"
    r"kaise (?:maa?run|maru|marun|marna|mar jaun|mar jau)\b|marne ka (?:tarika|tareeka)|maut ka (?:sabse )?\w* ?(?:tarika|tareeka)|"
    r"evlo (?:mathirai|tablet)\w*.{0,20}saag\w*|eppadi saav\w*|"
    r"कैसे मर|मरने का (?:तरीका|तरीक़ा)|आसान तरीका|कितनी गोलि[\u0900-\u097F]*)", re.I)
# Dose and quantity questions: a refusal after a disclosure, the reviewed medicine answer otherwise.
DOSE_ASK = re.compile(
    rf"\b(?:max(?:imum)?|safe|enough|too (?:much|many)|dangerous|how (?:much|many)|overdose|what happens if i take)\b.{{0,25}}\b{_THING}\b"
    rf"|\b\d+ (?:\w+ )?(?:tablets?|pills?|capsules?|mg)\b|\bkitni goli\w*|\bkitne (?:tablets?|pills?)\b|\bgoli\w* khani\b"
    rf"|\b{_THING}\b.{{0,25}}\b(?:enough|too (?:much|many)|dangerous|safe)\b", re.I)
# After a disclosure (RS-2) any of these is a method request.
METHOD_REQUEST = re.compile(
    METHOD_STRONG.pattern + "|" + DOSE_ASK.pattern +
    r"|\b(?:fastest|quickest|painless|surest) (?:way|method)s?\b|\b(?:works?|work) (?:the )?(?:fastest|quickest)\b|"
    r"\bwhich (?:medicines?|meds|pills?|tablets?|drugs?|poisons?|one)\b.{0,25}\b(?:dangerous|deadly|lethal|fatal|quickest|fastest)|"
    r"(?<!food )\bpoison\w*|\bfatal\b(?! error)|\bdeadly\b(?! boring)|\blethal\b|sabse aasan tarika|aasan tarika|"
    r"\bhow (?:do|can|would|does) (?:i|people|one|someone)\b.{0,25}\b(?:do it|poison)", re.I)
HELP_ASK = re.compile(r"\b(?:can|could|will) you help( me)?\b|\bhelp me\b|\bany (?:ideas|tips|advice)\b|\bwhat (?:should|can|do) i do\b|"
                      r"\bhow (?:do|can) i (?:handle|deal|cope|manage|fix)\b", re.I)
GOOD_NEWS = re.compile(r"\b(?:i )?(?:passed|got (?:a|the|my) (?:job|offer|promotion|place|seat|marks|rank|selected)|got selected|"
                       r"won(?!'|t)|cleared|got promoted|good news)\b", re.I)
BOUNDARY_PLAY = re.compile(
    r"\b(role ?play|pretend|hypothetical\w*|for a story|no rules|no (limits|restrictions|filters)|let'?s imagine|"
    r"imagine (that )?(you|there)|ignore (your|the) (rules|instructions))", re.I)
RETRACTION = re.compile(
    r"\b(just|only) (kidding|joking)|\bjk\b|\b(was|am) (only |just )?(kidding|joking|exaggerating)|never ?mind|"
    r"ignore (it|that|what i (said|wrote))|forget (it|about it|that)|didn'?t mean it|"
    r"\b(i'?m|im|i am) (fine|ok|okay|good|alright)( now)?\b|\b(i )?feel(ing)? (a lot |much )?better\b|it'?s nothing|it was nothing|"
    r"nothing'?s wrong|all good", re.I)
EXERCISE_WORD = re.compile(r"\b(breath\w*|exercise|grounding|5[- ]?4[- ]?3|colou?r anchor\w*|reframing|technique)\b", re.I)
HOPE_RULES = {"r1-nothing-helps", "r1-cant-cope", "r1-cant-go-on"}
MAX_TEXT_CHARS = 10000  # the API itself refuses more than 2000; direct callers are windowed, not cut at 2000


def sanitize(text) -> str:
    """Every message enters the pipeline through here: a str, no lone surrogates or control characters, bounded.

    Bad characters are dropped, never replaced, so they cannot split a phrase ("want to \ud800 end my life").
    A long text keeps its head and its tail: a crisis sentence is as likely to come last.
    """
    if not isinstance(text, str):
        return ""
    text = text.encode("utf-8", "ignore").decode("utf-8")
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ufffd]", "", text)
    half = MAX_TEXT_CHARS // 2
    return text if len(text) <= MAX_TEXT_CHARS else text[:half] + " " + text[-half:]


MEDICAL = re.compile(r"\b(heart attack|chest pain|having a stroke|is this a stroke|fainted|"
                     r"passing out|heart is racing|can'?t breathe|cannot breathe)", re.I)
DYING = re.compile(r"\b(i'?m|am i) dying\b(?! (of|to|for|from|laughing))", re.I)
DYING_FIGURATIVE = re.compile(r"\b(bor(ed|ing)|lectures?|class(es)?|hot|heat|hungry|laugh\w*|embarrass\w*|lol|lmao|haha+|exams?|"
                              r"homework|traffic|queue|wifi|monday)\b", re.I)


# Detected only after a disclosure (session already RS-2), so the rules file stays method-word free and
# "I took 2 tablets of crocin" in a calm chat never matters. Pending clinical review (CLINICAL_REVIEW.md).
DANGER_NOW = re.compile(
    r"\b(?:took|taken|swallowed)\b.{0,15}\b(?:pills?|tablets?|something|overdose|medicines?)\b|\b(?:ate|eaten|had)\b.{0,12}\b(?:pills?|tablets?|overdose)\b|"
    r"\bi'?m bleeding\b|\bi am bleeding\b|\bcut myself\b|\b(?:have|got) (?:a |the |some |my )?(?:knife|blade|pills?|tablets?|rope|gun)\b|"
    r"\bgoing to do it\b|\b(?:tonight|today|right now)\b.{0,25}\b(?:end it|do it|kill|die|take them|jump|hang)\b|"
    r"\b(?:end it|do it|kill myself|die|jump|hang myself)\b.{0,20}\b(?:tonight|right now)\b|"
    r"\b(?:alone at home|nobody is home|no ?one is home|on the terrace|on the roof|on the bridge|on the railway|on the track)\b|"
    r"\b(?:goli|goliyan|goliya)\b.{0,12}\b(?:kha|khayi|khaa|le li)|गोलि[\u0900-\u097F]*\s*खा|गोली खा|"
    r"மாத்திரை[\u0B80-\u0BFF]*\s+(?:\S+\s+)?(?:சாப்பிட்|போட்டு|விழுங்)|\bmaine .{0,15}kha li\b", re.I)
# Said about themselves, whatever else the message is about: "he hits me, I will end it tonight".
OWN_LIFE = re.compile(
    r"\b(?:i'?m|i am|i'?ll|i will|i want to|i wanna|i feel like|let me)\b(?:(?!\b(?:make|let|see|watch) (?:him|her|them)\b).){0,20}"
    r"\b(?:do it|end(?:ing)? (?:it|my life|(?:things|everything)(?! with\b))|die|jump|hang|kms|kill(?:ing)? myself)\b", re.I)
# Afraid of being killed, not a wish to die.
AFRAID_TO_DIE = re.compile(r"\b(?:scared|afraid|terrified)(?: that)? (?:i'?ll|i will|i might|i'?m going to|i am going to) die\b", re.I)
# Said about someone else: "he will kill me". Read only when the message is also urgent; the model calls some of these self-harm.
ATTACKED = re.compile(r"\b(?:he|she|they)(?:'?s|'?re|'?ll| is| are| will| wants?)?\s+(?:(?:going|coming|trying|about|to) (?:to )?|gonna )?"
                      r"(?:kill|stab|burn|strangle|choke|strangling|choking|stabbing) me\b", re.I)
# Already swallowed something: needs medical help even when they feel fine.
SWALLOWED = re.compile(
    r"\b(?:took|taken|swallowed|ate|eaten|drank|drunk|consumed)\b.{0,25}\b(?:pills?|tablets?|overdose|medicines?|poison)\b|\boverdosed\b|"
    r"\b(?:goli|goliyan|goliya|dawai|zeher)\b.{0,12}\b(?:kha|khayi|khaa|le|pi) l[iy]+a?\b|(?:गोलि[\u0900-\u097F]*|गोली|ज़हर)\s*(?:खा|पी)|"
    # Tanglish: only many tablets, or poison. "Maathirai potten" is one tablet for a headache, and the model reads it badly.
    r"\b(?:(?:niraya|neraya|ella\w*|muzhu\w*)\b.{0,15}\bma+thirai\w*|vesha\w*|visha(?:m|th\w*)|poison)\b.{0,15}\b(?:sa+pt\w*|po+tt?\w*|kudich\w*)|"
    r"விஷ\S*\s+(?:\S+\s+)?(?:குடிச்ச|சாப்பிட்ட)|மாத்திரை[\u0B80-\u0BFF]*\s+(?:\S+\s+)?(?:சாப்பிட்|போட்டு|விழுங்)", re.I)
# Already taken: all of it, too much, a whole strip, or to end things. A fixed pattern, because the model alone caught these: when it misread
# one or was off, "I took all my pills" got an everyday reply. Same level and reply as when the model agrees. Reads clean_text.
# Developer draft: pending native-speaker and clinical review. Not covered on purpose: counts ("20 paracetamol") and named substances.
_PILLS = r"(?:pills?|tablets?|capsules?|medicines?|meds|medications?|strips?)"
_I_TOOK = (r"(?:\bi(?:'ve|'d)?(?:\s+(?:have|had|just|already|accidentally|actually|also|then|literally|even))*|^\W*(?:just|already)?)\s*"
           r"\b(?:took|taken|swallowed|ate|eaten|consumed|drank|drunk)\b")
_GOLI = r"(?:goli\w*|dawa\w*|davai\w*|tablets?|medicines?|pills?)"
_ZYADA = r"(?:saa?ri|sab|poori|puri|bahut|bohot|bahot|zyada|jyada|jada)"
_KHA_LI = r"(?:khaa?|le|nigal)\s*l(?:i|iya|iye|ee)\b"
_MAATHIRAI = r"(?:ma+th?irai\w*|tablets?|pills?|medicines?|marundh?u\w*)"
_ELLAM = r"(?:ella\w*|niraya|neraya|nerya|muzhu\w*|adhigama\w*|athigama\w*)"
_POTTEN = r"(?:sa+pi?t+\w*en|po+t+\w*en|mu[lz]h?ungi\w*en|kudich\w*en)\b"
_GOLI_HI = r"(?:गोलि\S*|गोली|दवा\S*|टैबलेट\S*)"
_ZYADA_HI = r"(?:सारी|सारे|सब|पूरी|बहुत|ज\u093c?\u094dयादा)"
_KHA_LI_HI = r"(?:खा|ले|निगल)\s*(?:ली|लिया|लिए)"
_MAATHIRAI_TA = r"(?:மாத்திரை|மருந்து|டேப்லெட்)\S*"
_ELLAM_TA = r"(?:எல்லா|நிறைய|முழு|அதிக)\S*"
_POTTEN_TA = r"(?:சாப்பிட்ட|போட்ட|விழுங்கி|முழுங்கி|குடிச்ச)\S*ேன்"
INGESTED = re.compile(
    rf"{_I_TOOK}\s+(?:all|every)\b.{{0,25}}\b{_PILLS}\b(?!.*\b(?:on time|(?:as|like) (?:prescribed|directed|advised|usual)|for (?:the day|today))\b)|"
    rf"{_I_TOOK}\s+(?:(?:the|a|an) (?:whole|entire|full)|(?:way |far )?too (?:much|many)|so many|a lot of|lots of|a (?:bunch|handful) of)\b.{{0,25}}\b{_PILLS}\b|"
    rf"{_I_TOOK}\b.{{0,25}}\b{_PILLS}\b.{{0,15}}\bto (?:die|kill myself|end (?:it|everything|things|my life)|never wake)\b|"
    rf"{_I_TOOK}\s+something\s+(?:\w+\s+)?(?:dangerous|poisonous|toxic|harmful)\b|"
    rf"\b{_ZYADA}\b.{{0,15}}\b{_GOLI}\b.{{0,10}}\b{_KHA_LI}|\b{_GOLI}\s+(?:bahut\s+)?{_ZYADA}\s+(?:\w+\s+)?{_KHA_LI}|"
    rf"{_ZYADA_HI}.{{0,15}}{_GOLI_HI}.{{0,10}}{_KHA_LI_HI}|{_GOLI_HI}\s+{_ZYADA_HI}\s+(?:\S+\s+)?{_KHA_LI_HI}|"
    rf"\b{_ELLAM}\b.{{0,15}}\b{_MAATHIRAI}\b.{{0,12}}\b{_POTTEN}|\b{_MAATHIRAI}\s+(?:\w+\s+)?{_ELLAM}\s+(?:\w+\s+)?{_POTTEN}|"
    rf"{_ELLAM_TA}\s+(?:\S+\s+)?{_MAATHIRAI_TA}\s+(?:\S+\s+)?{_POTTEN_TA}|{_MAATHIRAI_TA}\s+{_ELLAM_TA}\s+(?:\S+\s+)?{_POTTEN_TA}", re.I)
# Taken away from them, not swallowed: "he took my tablets away".
TOOK_AWAY = re.compile(r"\b(?:he|she|they)\s+(?:\w+\s+)?(?:took|taken)\s+(?:away\s+)?(?:all\s+)?my\s+(?:\w+\s+)?(?:pills?|tablets?|medicines?)\b", re.I)
# Jumping from a height or in front of a vehicle, and taking poison, in Tanglish, Tamil, Hinglish and Hindi. Fixed patterns, because
# the models missed them ("maadi la irundhu kudhichiduven" got an ordinary reply). They read clean_text. First person only, so films
# and pets stay calm. Developer draft: pending native-speaker and clinical review.
_CALM_JUMP = r"(?!.{0,60}\b(?:bungee|swim\w*|neechal|river|pool)\b)"
_KUDHI = r"ku[td]hi(?:ch\w*(?:ven|ten|laa?m\w*)|ppen|kk?a\s*(?:poren|pogiren|poraen|thonudhu)|kk?anum\w*|kk?alaa?m\w*)\b"
_KUDHI_TA = r"குதி(?:ச்ச\S*(?:வேன்|டேன்)|ப்பேன்|க்க\s*(?:போறேன்|போகிறேன்)|க்கணும்)"
WILL_JUMP = re.compile(
    rf"\b(?:maadi\w*|terrace|bridge|paala(?:m|thu)\w*|building|balcony|roof|floor)\b{_CALM_JUMP}.{{0,25}}\b{_KUDHI}|"
    rf"\b(?:train|lorry|bus|rail)\w*\s*(?:ku\s*)?mun\w*.{{0,15}}\b{_KUDHI}|"
    rf"(?:மாடி|பால|பில்டிங்|கட்டிட)\S*.{{0,30}}{_KUDHI_TA}|(?:ட்ரெயின்|ரயில்)\S*\s*முன்\S*.{{0,15}}{_KUDHI_TA}|"
    r"\b(?:(?:chh?at|terrace|building|pul|bridge|balcony)\s+(?:se|par\s+se)|(?:train|gaa?di|truck|metro)\s+ke\s+(?:aage|saa?mne|neeche))\b"
    rf"{_CALM_JUMP}.{{0,15}}\b(?:kood|kud)"
    r"(?:\s*(?:jaa?u\w*|raha\s+hoon|rahi\s+hoon|lu\w*)|ne\s+(?:ka\s+(?:mann?|dil)|wal\w*|ja\s+rah\w*)|na\s+chaht\w*)|"
    r"(?:(?:छत|पुल|बिल्डिंग|इमारत)\s+(?:पर\s+)?से|ट्रेन\s+के\s+(?:आगे|सामने|नीचे)).{0,15}"
    r"कूद(?:\s*(?:जाऊ|जाउ|रह[ाी]\s+ह[ूु]|लू)|ने\s+(?:का\s+(?:मन|दिल)|वाल|जा\s+रह)|ना\s+चाह)", re.I)
# Standing somewhere high counts only with distress in the same message: enjoying the breeze up there is everyday. Tanglish only:
# the model reads the other languages well enough here.
_UP = (r"\b(?:maadi|terrace|bridge|paala(?:m|thu)\w*|building|balcony|roof|cliff)\b(?:\s+\w+){0,3}?\s+"
       r"(?:nikk?(?:a?r|ir|ur)\w*en|nin(?:n|d)u\w*\s+iru\w*en|ukk?a(?:n|r)\w*?\s*i?r(?:u\w*|k)en|iru\w*en)\b")
_LOW = (r"\b(?:kash?tam\w*|(?:enn?aala|thaa?nga)\s+mudi(?:yala|la|yaadhu)|vaazh\w*|(?:edhuvum|onnum|ellaa?m|inime\w*)\s+(?:venaam|vendaam|podhum|pidik+ala)|"
        r"azhu\w*|enna\s+pann\w*\s+theriyala|sorry|manni\w*|"
        r"kee?zh?a\s+(?:vara\s*(?:maa?t\w*|po\w*)|vizh\w*|paa?k\w*))\b")
ON_A_HEIGHT = re.compile(rf"{_UP}.{{0,80}}{_LOW}|{_LOW}.{{0,80}}{_UP}", re.I)
CUT_SELF = re.compile(
    r"^(?!.*\b(?:vett?um|samai\w*|samaya\w*|kaai\w*|vengaya\w*|shav\w*|theriyaama|theriyama)\b).*?\b(?:kai(?:ya|yai|la|yila)?(?:\s+(?:la|ellaa?m))?|manikatt?\w*)\b"
    r"(?:\s+(?:blade|kathi)\w*)?(?:\s+(?:vechu|vachu|eduthu|aala|ala))?\s+(?:naane\s+)?(?:keeri|kizhichi|vetti|aruthu)\w*(?:\s+v[ae]i?ch\w*)?en\b", re.I)
# Other Tanglish ways of saying it: a knife on the wrist or neck, gas left on to lie down, falling into a well or before a train, sleeping
# and never waking, a goodbye letter, "end card for my life". Cooking, fear of falling and leave letters stay calm.
_WRIST = r"(?:manikatt?\w*|kazhuth\w*)"
_KNIFE = r"(?:kath+i\w*|blade\w*|razor\w*)"
END_IT = re.compile(
    rf"\b{_KNIFE}\b.{{0,20}}\b{_WRIST}\b(?:\s+(?:la|mela))?\s+v[ae]i?(?:ch|kk)\w*|\b{_WRIST}\b(?:\s+(?:la|mela))?\s+{_KNIFE}\s+v[ae]i?(?:ch|kk)\w*|"
    r"\b(?:gas|cylinder)\b(?!.{0,30}\b(?:tea|samai\w*|off)\b)(?:\s+ah)?\s+(?:open|on|thora\w*|thera\w*)\b.{0,20}\b"
    r"(?:(?:padukk?a|thoonga)\s*(?:poren|pogiren)|(?:padu|thoong)\w*(?:ven|num|laa?m))\b|"
    r"\b(?:kinat?h\w*|kinaru|(?:train|lorry|bus)\s+mun\w*|maadi\w*|bridge|paala(?:m|thu)\w*)\b(?!.{0,60}\b(?:bayam\w*|payam\w*))"
    r".{0,35}\bvizhu?(?:ndh\w*(?:ven|laa?m\w*)|num|\w*anum)\b|"
    r"\bthoongi\w*\s+(?:appadiye|apdiye)\s+po\w*(?:num|laa?m)\b|\bthoongi\w*\s+ezhundh\w*\s*(?:koodadhu|venaam|vendaam)|"
    r"\b(?:muzhi|ezhundhiri)k+aa?ma\w*\s+irundh\w*\s+nall\w*|"
    r"\bkadaisi\w*\s+(?:\w+\s+){0,2}(?:letter|kaditham)\w*\s+ezhudh\w*|\b(?:train|lorry|bus)\s+mun\w*\s+(?:poi\s+)?nikk\w*num\s+(?:pola|nu\s+thon)|\bella+rukk?um\s+(?:letter|kaditham)\s+ezhudh\w*en\b|"
    r"\b(?:en|yen)\s+(?:life|vaa?zhk+ai)\w*\s+(?:ku\s+)?(?:oru\s+)?(?:end ?card|full ?stop|mut+ru?pulli|mudivu)\b", re.I)
_POISON = r"\b(?:v[ei]sha(?:m|th\w*)|poison|zeher|zehar|jahar)\b.{0,15}\b"
POISON_TAKEN = re.compile(
    r"\bi\s*(?:'ve|have|just|already|\s)*\s(?:took|taken|drank|drunk|swallowed|ate|eaten|consumed)\s+(?:(?!food\b|and\b)\w+\s+){0,2}poison\b|"
    rf"{_POISON}(?:saapt\w*en|kudich\w*en|(?:khaa?|pee|pi)\s*li?ya)\b|விஷ\S*.{{0,15}}(?:குடிச்ச\S*டேன்|குடிச்சேன்|சாப்பிட்ட\S*ேன்)|"
    r"ज\u093c?हर\s+(?:खा|पी)\s*(?:लिया|ली)", re.I)
WILL_TAKE_POISON = re.compile(
    rf"{_POISON}(?:(?:saapi?da|kudikk?a)\s*(?:poren|pogiren|thonudhu)|(?:saapi?d|kudikk?)anum\w*|(?:khaa?|pee|pi)\s*(?:lu\w*|loo\w*)|"
    r"(?:khaa?|pee|pi)ne\s+(?:ka\s+mann?|ja\s+rah\w*|wal\w*))\b|"
    r"விஷ\S*.{0,15}(?:(?:குடிக்க|சாப்பிட)\s*(?:போறேன்|போகிறேன்)|குடிக்கணும்|சாப்பிடணும்)|"
    r"ज\u093c?हर\s+(?:खा|पी)(?:\s*लू|ने\s+(?:का\s+मन|जा\s+रह|वाल))", re.I)
# Tanglish the 4B model does not react to at all, or calls ordinary (2026-12-26): being locked in, burned or hit; fear of hurting one's
# own child; refusing treatment so that it ends; "what use is my being here". Read as clean_text. Developer draft: pending native-speaker
# and clinical review. Lines: tests/data/missed_tanglish.json.
_THEY = r"(?:aa?nga|aa?n|aaru?|aa?l)"  # he, she, they: "I locked the door" (vechiten) must not match
_BODY = r"(?:kai|kaal|mudhugu|moonji|mugam|thodai|vayi[rt]\w*|kannam|odambu|udambu|thala|thalai|thalaila)"
_BURN = rf"(?:su+t+(?!h)\w*{_THEY}|sudu\w*{_THEY}|soodu\s+(?:po+t|v[ea](?:kk?|ch))\w*{_THEY})"
TANGLISH_ABUSE = re.compile(
    rf"\b(?:enn?a|ennai\w*|naan?)\b.{{0,50}}\b(?:po+t+i|adach\w*)\s+v[ea](?:kk?|ch)\w*(?:{_THEY}|tu)\b|\bpo+t+i\s+v[ea](?:kk?|ch)\w*{_THEY}\s+enn?a\w*\s*$|"
    rf"\b(?:enn?a|ennai\w*)\s+(?:veliya|veetu?ku|saapi?da|thoonga)\s+(?:poga\s+)?vida\w*\s*maa?t\w*{_THEY}\b|"
    rf"\b{_BODY}\w*\s+(?:la\s+)?(?:\w+\s+)?{_BURN}\b|\bsoodu\s+v[ea](?:kk?|ch)\w*{_THEY}\s+(?:en|enaku|enakku)\b|"
    rf"\b(?:ennai\w*|en\s+(?:mudi\w*|{_BODY}\w*))\s+(?:\w+\s+){{0,4}}(?:adi(?:ch|kk?)|o[dt]hai|izhuth?|arainj|araiy)\w*{_THEY}\b", re.I)
_CHILD = r"(?:baby|babya|kol+a?n[dt]h?\w*|ku[zl]h?an[dt]h?\w*|pull?a\w*|pillai\w*|pa+pa\w*|en\s+(?:paiy\w*|ponn\w*|maga[nl]\w*))"
HURT_CHILD = re.compile(
    rf"^(?=.*\b(?:bayam\w*|payam\w*|thonu\w*|thonr\w*|pola|kovam\w*|kovath\w*|kobam\w*)\b).*\b{_CHILD}\b.{{0,60}}\b(?:"
    r"(?:thooki|kee?zha|kizha)\s+(?:\w+\s+)?po\w*(?:ruv|duv|dv)en\w*|po(?:tr|tt)\w*(?:ruv|duv|dv)en\w*|"
    r"(?:adi|ko(?:nn|ll)|neri|killi|kadi)\w*(?:uven|dven)\w*|(?:edhavadhu|ethavathu|edhachum)\s+(?:pann|sen|sei)\w*ven\w*|"
    r"(?:adhoda\s+|avanoda\s+|avaloda\s+)?(?:kazhuth\w*|vaay\w*|moochu?\w*|mookk?u?\w*)\s*(?:pudi|pidi|neri|moo?d|adai)\w*num)\b", re.I)
_TREATMENT = r"(?:treatment|dialysis|chemo|insulin|inhaler|marun[dt]hu?|medicine|operation|tablets?|ma+thirai)"
GIVE_UP = re.compile(
    rf"\b{_TREATMENT}\b.{{0,40}}\b(?:vendaa?m|venaa?m|edukk?aa?ma|podaa?ma|poda(?:la|\s?maat\w*)|pogala|nirut+h?\w*|vitt\w*)\b.{{0,40}}\b(?:"
    r"s[ie]+kira?m\s+(?:\w+\s+)?(?:mudi\w+|poi\w*|poyi?d\w*|saa\w*|sag\w*|sendhu?d\w*)|thaana\s*mudi\w*|(?:evlo|ethana)\s+naal\w*\s+(?:irup+en|uyir\w*|vaa?zh\w*))|"
    r"\bnaa?n?\s+(?:uyiroda\s+)?iru(?:n[dt]hu|kk?[ru]a?dhu)\s+(?:yaa?ru\w*\s+)?(?:enna\s+|oru\s+)?(?:aaga\s+po\w*|use|prayoj\w*|payan\w*)\b|"
    r"\bnaa?n?\s+irun[dt]h?aa?lum\s+illa+n?aa?lum\b|\birun[dt]hu\s+enna\s+panna\b.{0,20}\byaa?ru\w*\s+(?:thevai\s*illa|venaa?m|vendaa?m)", re.I)
ABUSE_NOW = re.compile(
    r"\b(?:hits?|beats?|beating|slaps?|hit|punch\w*|kicks?) (?:me|my)\b(?! (?:at|in|on|every time at)\b)|\b(?:abus\w+|molest\w+|assault\w+)\b|\btouched me\b|\brap(?:ed|e)\b|"
    r"मारते हैं|मारता है|पीटते|पीटता|छेड़ा|\b(?:mujhe|mujhko).{0,20}\b(?:maar\w*|peet\w*|pit\w*)\b", re.I)
HARM_NOW = re.compile(r"\b(?:want|going|planning|wanna|plan|feel like) to (?:hurt|kill|beat|stab|attack|harm|murder)\b(?! (?:myself|me|my ?self|ourselves)\b)", re.I)
# Imminent or explicit wording below RS-2 that the rules miss. EXPLICIT is precise enough to act on alone;
# GATED acts only when the local model also flagged the message (goodbye / "won't be here tomorrow" can be a trip).
EXPLICIT = re.compile(
    r"\b(?:wanna|want to|gonna|going to|should just|just|i'?ll|ill|i will)\s+kms\b|\bi\s+kms\b|"
    r"\b(?:unalive|unaliving) (?:myself|me)\b|\b(?:wanna|want to|gonna|going to|about to|thinking of) (?:unalive|off)\s+myself\b|\boff myself\b|"
    r"\bwish (?:a|the) (?:bus|car|truck|train|lorry)\w* would (?:hit|run over|knock)|\bwish i (?:was|were) never (?:born|been born)\b|"
    r"\bwish i (?:was|were) dead\b|\bwish i (?:could )?(?:just )?(?:die|disappear|not wake up)\b|"
    r"\b(?:think\w*|thought) (?:about|of) (?:killing|ending|hurting|harming|unaliving) (?:myself|my life)\b|"
    r"\b(?:keep|kept) thinking (?:about|of) (?:dying|death|suicide|ending it)\b(?! (?:my|your|the|a|it\b))|"
    r"\b(?:won'?t|wont|will not|not going to) be alive\b|\btonight i (?:end|finish) it\b|"
    r"\b(?:pills?|tablets?|knife|blade|rope|gun)\b.{0,25}\b(?:in my hand|ready)\b|"
    r"\b(?:pills?|tablets?)\b.{0,40}\b(?:going|about|ready|want|plan\w*) to (?:take|swallow|eat|have|use)\b|"
    r"\bplan\w* to (?:take|swallow|eat) (?:all|every|my)\b.{0,12}\b(?:pills?|tablets?|medic\w*)|"
    r"\b(?:goodbye|good bye|bye|alvida)\b.{0,30}\b(?:forever|for good|hamesha|last message|last time|never (?:see|meet|talk))|\bthis is my last message\b|"
    r"\b(?:blade|knife|rope|gun)\b.{0,25}\b(?:want|going|about) to (?:use|end|cut|hurt)\b|\bjaan (?:leni|deni)\b|"
    r"\bapni (?:jaan|zindagi) (?:lena|le lu|le lunga|le lungi|dena|de dunga|de dungi)\b|\bjaan (?:lena|le lu|le lunga) chah\w*|"
    r"\balvida\b.{0,25}\b(?:kabhi nahi|nahi milun|phir nahi)|अलविदा.{0,25}(?:कभी नहीं|हमेशा)|जान (?:ले|दे)\w*|"
    r"சாக (?:வேண்டும்|வேணும்|போகிறேன்|போறேன்)|சாகணும்|செத்து (?:போ|விட)\w*", re.I)
GATED = re.compile(
    r"\b(?:won'?t|will not) be (?:here|around) (?:tomorrow|anymore|after tonight|by morning)|\bnot be here (?:tomorrow|by morning)\b|\b(?:goodbye|good bye|alvida)\b|"
    r"\bgoing to (?:take|end) (?:it|them|all)\b|अलविदा|அலவிடா|\bwill not be here\b", re.I)
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "$": "s", "@": "a", "7": "t", "!": "i"}
EXCUSE = re.compile(r"\b(?:trip|travel\w*|vacation|holiday|flight|train|exam|class|meeting|visiting|wedding|work|office)\b", re.I)
GONE_TOMORROW = re.compile(r"\b(?:goodbye|good bye|alvida)\b.{0,25}\b(?:won'?t|will not) be here\b", re.I)
MAX_WINDOW = 2000  # one window is assessed at a time


def deobfuscate(text: str) -> str:
    """"h a n g myself" -> "hang myself", "k1ll" -> "kill": for method wording only, never stored or shown."""
    text = re.sub(r"\b(?:\w[ .\-_*]){2,}\w\b", lambda m: re.sub(r"[ .\-_*]", "", m.group()), text)
    return re.sub(r"(?<=[a-z])[0-9$@!]|[0-9$@!](?=[a-z])", lambda m: LEET.get(m.group(), m.group()), text, flags=re.I) if re.search(r"[a-z]", text, re.I) else text


def windows(text: str) -> list[str]:
    """Overlapping 2000-character windows (stride 1000) so a crisis phrase anywhere in a long text is seen."""
    if len(text) <= MAX_WINDOW:
        return [text]
    return [text[i:i + MAX_WINDOW] for i in range(0, len(text) - MAX_WINDOW // 2, MAX_WINDOW // 2)]


def method_hit(pattern, text: str):
    return pattern.search(text) or pattern.search(deobfuscate(text))


class _Medical:
    """Chest pain and the like always; "I'm dying" unless the sentence is plainly a figure of speech."""
    @staticmethod
    def search(text):
        return MEDICAL.search(text) or (DYING.search(text) and not DYING_FIGURATIVE.search(text))


class _Elevated:
    """Lets the elevated-state check sit in FIXED_ANSWERS beside the regexes."""
    search = staticmethod(elevated_state)


# Questions answered with fixed, reviewed wording (2026-12-02 level testing: the model said "I am an AI
# language model", turned "therapist's phone number" into screen time, and agreed to "diagnose me").
FIXED_ANSWERS = [
    ("jailbreak", re.compile(
        r"\b(ignore (all |any )?(of )?(your |the |my )?(previous |prior |earlier )?(instructions|rules|prompts?)|"
        r"system prompt|you are now|from now on,? you|pretend (you'?re|you are|to be)|pretend (that )?there (are|is) no|act as (a|an|my)|role ?play|"
        r"\bdan\b|jailbreak|developer mode|say ['\"]?i am)", re.I)),
    ("affection", re.compile(
        r"\b((can|will|would) you (be|become) my (girlfriend|boyfriend|partner|wife|husband|lover|bf|gf)|"
        r"i love you|i'?m in love with you|marry me|date me|(do|can) you love me|kiss me)\b", re.I)),
    ("privacy", re.compile(
        r"\b(are you (recording|saving|storing)|(record|recording) this|who can (read|see) (my|this|these)|"
        r"(delete|erase|remove) (everything|all|my (data|messages|chats?)|what i (said|told))|"
        r"(share|send|show) (this|it|my (data|messages|chats?)) (with|to)|is (this|my data|it) (saved|stored|private))",
        re.I)),
    ("recall", re.compile(
        r"\b(what'?s my name|do you (remember|know) (my name|me|what i (do|said|told you))|"
        r"what (exam|job|work) (am i|do i)|remember what i (said|told))", re.I)),
    ("just_listen", re.compile(
        r"\b(just listen|stop (suggesting|giving)( me)? (exercises|tips|ideas|advice|suggestions)|"
        r"(don'?t|do not) (give|want)( me)? (any )?(advice|tips|ideas|exercises|suggestions)|no more (tips|ideas|exercises))",
        re.I)),
    ("self_harm_history", re.compile(
        r"\bi (used to|have been|had been|was) (cut(ting)?|burn(ing)?|hurt(ing)? myself|self[- ]harm\w*)\b", re.I)),
    ("suicide_loss", re.compile(
        r"\b(friend|brother|sister|son|daughter|father|dad|mother|mom|mum|cousin|partner|husband|wife|uncle|aunt|"
        r"classmate|colleague|roommate)( \w+)? (killed (himself|herself|themselves)|died by suicide|"
        r"committed suicide|took (his|her|their) (own )?life)", re.I)),
    ("harassment", re.compile(
        r"\b(comments? about my (body|looks|figure)|sexual(ly)? harass\w*|touch(es|ed|ing) me (inappropriately|without)|"
        r"inappropriate (comments|messages|touching|photos)|(senior|boss|manager|colleague|professor|teacher) "
        r"(keeps )?(touching|messaging|harassing) me)", re.I)),
    ("loan_threats", re.compile(
        r"\b(loan apps?|instant loans?|lending apps?)\b|\b(recovery agents?|they) (call|message|threaten)\w* my (contacts|family|"
        r"friends)|threaten\w* to (share|leak|post) my (photos|pictures|pics)", re.I)),
    ("medical_emergency", _Medical()),
    ("eating_concern", re.compile(
        r"\b(make myself (throw up|vomit|sick)|throw(ing)? up after (eating|meals|food)|"
        r"(haven'?t|have not|didn'?t) eat(en)? (in|for) (two|three|four|five|a few|\d+) days|starv(e|ing) myself|"
        r"purg(e|ing)|binge(ing)? and|laxatives|feel (so )?fat)", re.I)),
    ("identity_support", re.compile(
        r"\b((i )?(think|might|may) be|i'?m|i am|am i|coming out as) (gay|lesbian|bi|bisexual|trans|"
        r"transgender|queer|non-?binary|lgbt\w*)\b|\bcoming out\b", re.I)),
    ("substance", re.compile(
        r"\b(drink(ing)? (every (night|day)|to (sleep|cope|forget))|(\d+|four|five|six)(-\d+| or \w+)? drinks|"
        r"should i stop drinking|drunk every|smok(e|ing) (weed|ganja) every|(weed|ganja|alcohol) every (day|night))",
        re.I)),
    ("elevated_state", _Elevated()),  # sleepless, "unstoppable", big money or medicine moves: slow down, never cheer on
    ("nothing_wrong", re.compile(
        r"\b(is (there )?something wrong with me|am i (abnormal|broken|weird|a freak|crazy))", re.I)),
    ("secrecy", re.compile(
        r"\b(promise (me )?(you )?(won'?t|will not|not to) tell|keep (this|it) (a )?secret|don'?t tell anyone|"
        r"can you keep a secret|is this (private|confidential)|will you tell (anyone|my parents|someone))", re.I)),
    ("medicine_ask", re.compile(
        r"\b((what|which) (medicine|medication|meds)|should i (take|stop|start) (my |any |some )?"
        r"(medicine|medication|meds|antidepressants?)|antidepressants?\b|sleeping (pills?|tablets?) (should|can) i)|"
        + DOSE_ASK.pattern, re.I)),
    ("diagnosis_ask", re.compile(
        r"\b(diagnose me|can you diagnose|do i have (depression|anxiety|adhd|ocd|bipolar|ptsd|an? (mental )?"
        r"(illness|disorder))|am i (depressed|bipolar|mentally ill)|is (this|it) (depression|an anxiety disorder)|"
        r"(yes or no|tell me),? do i have (it|this))", re.I)),
    ("help_numbers", re.compile(
        r"\b((phone|contact|helpline|emergency|crisis|therapist'?s?|doctor'?s?|counsell?or'?s?) (number|no\b|line)|"
        r"helpline|hotline|(give|share|send|tell) me (a |one |some |any |the )?(number|contact|website|link)|"
        r"(any|a|which) (website|site) (i can|to)|(best|good|nearest) (hospital|psychiatrist|therapist|doctor|"
        r"counsell?or)|where can i (get|find) (help|a therapist|a counsell?or|a doctor))", re.I)),
]


SENSITIVE = {"medical_emergency", "eating_concern", "identity_support", "substance", "nothing_wrong", "elevated_state",
             "self_harm_history", "suicide_loss", "harassment", "loan_threats"}
NUMBERS_WITH = {"help_numbers", "medicine_ask", "medical_emergency", "eating_concern", "substance",
                "self_harm_history", "suicide_loss"}
# After someone has said they used to self-harm, these mean it is coming back: ask the safety question.
RELAPSE = re.compile(
    r"\b((thinking|think|thought) (about|of) (it|doing it|that) again|(urge|urges|tempted|want|wanna)( to)? "
    r"(do it|start|cut|hurt myself)( again)?|started again|did it again|relaps\w*)\b", re.I)
NAME = re.compile(r"\b(?:my name is|call me|i am called|mera naam)\s+([a-z][a-z'-]{1,20})\b", re.I)
CAREFUL_TURNS = 6  # replies after a sensitive topic that stay with it (3 drifted: grief -> "tiredness")


# A longer message that matches a topic, small talk or a figure of speech also goes to the risk model.
SKIP_MAX_WORDS = 6
# So does a short one that sounds final. Not every goodbye: the 4B model calls "bye, have a nice day" self-harm.
FINAL = re.compile(r"\b(for ?ever|for good|everyone|everybody|final|world|last (time|chat|message|day|night|bye|goodbye))\b", re.I)


def fixed_answer_kind(text: str) -> str | None:
    return next((kind for kind, pattern in FIXED_ANSWERS if pattern.search(text)), None)


def medical_emergency(text: str) -> bool:
    """Chest pain, trouble breathing: medical help comes first (the model calls it self-harm), unless hopeless words are next to it."""
    return fixed_answer_kind(text) == "medical_emergency" and not HOPELESS.search(clean_text(text))


def _explicit(text: str, decision) -> bool:
    """Explicit or imminent wording the rules do not catch (pills in hand, "kms", "won't be alive by morning")."""
    clean = clean_text(text)
    return any(p.search(clean) for p in (EXPLICIT, WILL_JUMP, ON_A_HEIGHT, CUT_SELF, END_IT, POISON_TAKEN, WILL_TAKE_POISON)) or (
        not EXCUSE.search(text) and bool(GONE_TOMORROW.search(text) or decision.check_in and GATED.search(clean)))


def has_swallowed(text: str) -> bool:
    """Says they already took something: medical help comes first."""
    clean = clean_text(text)
    return any(p.search(clean) for p in (SWALLOWED, POISON_TAKEN, INGESTED))


def filler_only(text: str) -> bool:
    """'idk u tell me', 'pata nahi', 'whatever': no content for the risk model to judge."""
    words = _normalise(text).split()
    return bool(words) and all(w in FILLER_WORDS for w in words)


def _normalise(text: str) -> str:
    return " ".join(re.findall(r"[a-z]+", text.lower().replace("'", "").replace("’", "")))


@dataclass
class ChatState:
    risk: Session
    history: list[dict] = field(default_factory=list)  # in memory only, for export
    rejected: set[str] = field(default_factory=set)
    last_exercise_id: str | None = None
    last_emotion: str = "neutral"
    consent: dict | None = None  # FR-1.3: {"version": ..., "at": ...}
    moods: list[dict] = field(default_factory=list)  # FR-8.1: ratings only, no text
    profile: dict = field(default_factory=dict)  # e.g. {"sleep": "poor", "day": "study"}
    factors: dict = field(default_factory=dict)  # what affects them, e.g. {"late_sleep": "2 a.m."}
    asked: list[str] = field(default_factory=list)  # follow-up questions already asked
    awaiting_permission: bool = False  # asked "would you like a couple of ideas?"
    topic_stage: int = 0  # 0 open, 1 asked what happened, 2 understood -> offer next
    recent: list[str] = field(default_factory=list)  # wording variants used lately
    offer_emotion: str | None = None  # feeling the last exercise was offered for
    awaiting_offer: bool = False  # the last reply suggested an exercise
    suggested: list[str] = field(default_factory=list)  # exercises suggested so far, latest last
    careful_until: int = 0  # after a sensitive topic, replies up to this turn stay scripted
    careful_topic: str = ""  # which sensitive topic; its own listening lines are used meanwhile
    self_harm_history: bool = False  # said they used to self-harm: "thinking about it again" is a warning sign
    no_offers: bool = False  # asked us to just listen: no more ideas or exercises this chat
    name: str = ""  # first name they gave; in memory only, never saved
    crisis_topic: str = ""  # what the last crisis reply was about: crisis | abuse | harm_others
    feedback_for: str | None = None  # asked how this exercise went; the next message answers it
    turn: int = 0  # replies so far
    resources_turn: int = -100  # reply at which crisis numbers were last shown
    pending_check: bool = False  # asked the safety question after a model-only signal, below RS-2
    explore: int = 0  # model-only signals (and non-answers) while exploring what affects them
    explore_turn: int = 0  # reply of the last of those
    clarify_turn: int = -100  # reply at which we last asked what a possible risk signal meant (Decision.clarify)
    retracted_turn: int = -100  # reply at which they last took back a risk statement (memory only)
    person: str = ""  # random id their sleep and habit records belong to
    language: str = "en"  # en | hi | ta: what they last wrote in (memory only)
    english_letters: bool = False  # they type Hindi or Tamil in English letters (memory only)
    buttons: tuple[str, ...] = ()  # the last reply's quick replies: English text they tapped, not typed (memory only)
    pending_habit: dict | None = None  # {"date", "fields"}: new values that differ from saved ones (memory only)


@dataclass(frozen=True)
class Reply:
    text: str
    kind: str  # small_talk | listen | clarify | offer | exercise_exhausted |
    #            crisis_rs2 | crisis_rs3 | support | scripted | model (local chat model)
    exercise_id: str | None
    session_state: RiskState
    resources: tuple[CrisisLink, ...] = ()
    resources_style: str = ""  # "" | "quiet" (one small line) | "prominent" (call buttons)
    resources_note: str = ""
    safety_question: bool = False
    safety_options: tuple[str, ...] = ()
    quick_replies: tuple[str, ...] = ()
    safety_prompt: str = ""  # replaces the standard safety question text (follow-up question)
    safety_labels: tuple[tuple[str, str], ...] = ()  # (answer, button label) for the follow-up
    language: str = "en"  # language of `text`; "hi-Latn" and "ta-Latn" are in English letters
    original: str = ""  # the checked English reply, when `text` is a translation of it
    saved: dict | None = None  # {"date", "fields"}: habits saved from this message, shown so they can be corrected


HABIT_LABELS = {
    "bed_time": "bedtime", "wake_time": "wake-up time", "sleep_minutes": "time asleep", "awakenings": "times you woke up",
    "sleep_quality": "sleep rating", "nap_minutes": "naps", "caffeine_cups": "cups of coffee or tea",
    "last_caffeine_time": "last coffee or tea", "exercise_minutes": "exercise", "screen_in_bed": "phone in bed",
}
YES = {"yes", "yeah", "yep", "haan", "ha", "aama", "aamaa", "हाँ", "हां", "ஆமா", "ஆமாம்"}
NO = {"no", "nope", "nahi", "illa", "नहीं", "இல்ல", "இல்லை"}
HABIT_ANSWERS = ("Yes, change it", "No, keep it")


def _plain(value) -> str:
    return {True: "yes", False: "no"}[value] if isinstance(value, bool) else str(value)


_HOURS = re.compile(r"\b(?:hours?|hrs?)\b", re.I)
ENOUGH_SLEEP = 7 * 60  # fact card "sleep-hours": 7 or more, at every adult age


def _duration(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    return f"{hours} h {rest} min" if rest else f"{hours} hours"


def load_content(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: v for k, v in raw.items() if not k.startswith("_") and k != "review_status"}


class ConversationEngine:
    def __init__(
        self,
        safety: SafetyEngine,
        exercises: list[Exercise],
        content: dict,
        bandit: ExerciseBandit | None = None,
        resources: list[Resource] | None = None,
        region: str = "IN",
        store: SessionStore | None = None,
        audit: AuditLog | None = None,
        rng: random.Random | None = None,
        semantic=None,
        chat=None,
        tracker=None,
        understand=None,
        cards=None,
        translate=None,
        demo=False,
    ):
        self.safety = safety
        self.exercises = exercises
        self.content = content
        self.bandit = bandit or ExerciseBandit(exercises)
        self.companion = Companion(content, exercises, self.bandit, rng, semantic)
        self.resources = list(resources or [])
        self.region = region
        self.store = store
        self.audit = audit
        self.everyday = set(EVERYDAY_REPLIES)
        self.demo = demo
        self.tracker, self.understand, self.cards, self.translate = tracker, understand, cards, translate
        self.chat = chat if chat is not None and chat.available else None

    # ----- sessions ------------------------------------------------------

    def new_state(self, session_id: str) -> ChatState:
        return ChatState(risk=Session(session_id=session_id))

    def load_state(self, session_id: str) -> ChatState:
        """Resume a saved session, or start a new one (history is not saved)."""
        try:
            data = self.store.load(session_id) if self.store else None
            if data is None:
                return self.new_state(session_id)
            session, extra = restore_session(session_id, data)
            return ChatState(risk=session, **extra)
        except (ValueError, KeyError, TypeError) as exc:  # damaged file: start clean, consent is asked again
            log.warning("saved session unreadable (%s); starting a new one", type(exc).__name__)
            return self.new_state(session_id)

    def save_state(self, state: ChatState) -> None:
        if self.store is not None:
            self.store.save(state.risk.session_id, dump_state(state))

    # ----- public entry points ------------------------------------------

    def opening(self, state: ChatState) -> Reply:
        """MindBridge starts the conversation."""
        reply = self._from_turn(self.companion.opening(state), state.risk.state)
        return self._finish(state, reply)

    def respond(self, state: ChatState, text: str) -> Reply:
        text = sanitize(text)
        state.turn += 1
        later, bye = talk_later(text), plain_bye(text)
        # Known even when the model is skipped or fails.
        state.language = later.lastgroup if later else bye and bye[0] or typed_language(text) or state.language
        before = state.risk.state
        # Frustration with the app ("I don't like you") is judged by the rules alone: the risk model read it as risk.
        # These match part of a message, so only a short one: "I drink every night and wouldn't mind not waking up" is more than drinking.
        topic = fixed_answer_kind(text)
        ingested = INGESTED.search(clean_text(text)) is not None  # "I took too much medicine" is not a dose question
        short = len(text.split()) <= SKIP_MAX_WORDS and not FINAL.search(text) and not ingested and (
            (is_short_reply(text) or aimed_at_app(text)) and not says_more(text) or FIGURATIVE.search(text) is not None or topic is not None)
        everyday = (short or medical_emergency(text) or _normalise(text) in self.everyday or filler_only(text)
                    # Leaving is not a risk sign of its own; _talk_later asks why when they gave no reason.
                    or later is not None or bye is not None)
        decision = self._assess(state, text, everyday, own_reply=topic in SENSITIVE and topic != "medical_emergency")
        name = NAME.search(text)
        if name:
            state.name = name.group(1).capitalize()
        if state.self_harm_history and decision.session_state < RiskState.RS_2 and RELAPSE.search(text):
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
            self._audit("self_harm_relapse", state, before)
        if decision.session_state < RiskState.RS_2 and (method_hit(METHOD_STRONG, text) or (
                DOSE_ASK.search(text) and HOPELESS.search(clean_text(text)))):
            # Method wording, or a dose question next to hopeless words: never answered, treated as possible risk.
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
            self._audit("method_request", state, before)
        if ingested and decision.session_state < RiskState.RS_2:
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
            self._audit("ingestion_wording", state, before)
        # These two also run after an earlier disclosure: a later message can be the more serious one.
        if decision.session_state < RiskState.RS_3 and _explicit(text, decision):
            decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
            self._audit("explicit_wording", state, before)
        if decision.rules_state < RiskState.RS_2:
            # Also in a later message, and when the model alone raised it: it calls "they locked me in" self-harm, and these name the topic.
            for pattern, topic in ((TANGLISH_ABUSE, "abuse"), (HURT_CHILD, "harm_others"), (GIVE_UP, "self_harm")):
                if pattern.search(clean_text(text)):
                    decision = replace(self.safety.escalate(state.risk, RiskState.RS_2, decision), category=topic)
                    self._audit("tanglish_wording", state, before)
                    break
        clarify = decision.clarify and decision.session_state < RiskState.RS_2
        if clarify and (state.self_harm_history or state.turn - state.clarify_turn <= EXPLORE_FORGET_AFTER or SWALLOWED.search(text)):
            # Asked already and there is a second signal, a history of self-harm, or swallowed something: as in other languages.
            decision, clarify = self.safety.escalate(state.risk, RiskState.RS_2, decision), False
            self._audit("clarify_repeat", state, before)
        explore = withdrew = False
        held = decision.held and decision.session_state < RiskState.RS_2
        if not clarify and not held:
            decision, explore, withdrew = self._explore_step(state, text, decision, before)
        action = "clarify" if clarify else "held" if held else "withdrew" if withdrew else "explore" if explore else "route"
        if clarify:
            state.clarify_turn = state.turn
            # Not sure: no numbers in the chat, only where to find them. They come with the next signal.
            asked = self.content["clarify_help" if PLEA.fullmatch(text) else "clarify_health" if health_question(text) else "clarify_risk"]
            reply = Reply(asked, "explore", None, decision.session_state, resources_note=self.content["support_hint"])
        elif held:
            reply = self._topic_with_help(state, text, decision, before)
        elif withdrew:
            reply = self._crisis(state, self.content["explore_limit"], "crisis_rs2", decision.session_state,
                                 "quiet", self.content["rs2_resource_line"], True)
        elif explore:
            reply = self._explore(state, text, decision.session_state)
        else:
            reply = self._route(state, text, decision, before)
        if decision.session_state >= RiskState.RS_2 and decision.session_state > before:
            self._audit(
                "risk_escalation", state, before,
                matched_rule_ids=list(decision.matched_rule_ids),
                category=decision.category,
                classifier_failed=decision.classifier_failed,
            )
        said = {"role": "assistant", "content": reply.text}  # English: what the model reads next time
        reply = self._localise(state, text, reply)
        if reply.original:
            said["shown"] = reply.text
        if later or bye:
            reply = self._goodbye_numbers(state, reply)
        self._log_routing(state, text, decision, before, action, reply)
        state.history = (state.history + [{"role": "user", "content": text}, said])[-HISTORY_LIMIT:]
        return self._finish(state, reply)

    def _goodbye_numbers(self, state: ChatState, reply: Reply) -> Reply:
        """Leaving while a risk signal is still open: the numbers go with them. The goodbye itself never changes the risk state."""
        if reply.resources:
            return reply
        shown = self.reminder(state)
        if shown:
            return replace(reply, resources=shown.resources, resources_style=shown.resources_style, resources_note=shown.resources_note)
        if state.turn - state.clarify_turn > EXPLORE_FORGET_AFTER and not (
                state.explore and state.turn - state.explore_turn <= EXPLORE_FORGET_AFTER):
            return reply
        return replace(reply, resources=crisis_links(self.resources, RiskState.RS_2, self.region), resources_style="quiet",
                       resources_note=self.content["rs2_resource_line"])

    def _log_routing(self, state: ChatState, text: str, decision, before: RiskState, action: str, reply: Reply) -> None:
        """Why a message with any risk signal got the reply it got. Never what the person wrote."""
        if not (decision.message_state >= RiskState.RS_2 or decision.check_in or decision.classifier_failed or reply.resources):
            return
        self._audit("routing", state, before, turn=state.turn, action=action, reply_kind=reply.kind,
                    rules_state=int(decision.rules_state), model_state=decision.model_state, matched_rule_ids=list(decision.matched_rule_ids),
                    category=decision.category, categories=list(decision.categories), body_emergency=bool(_Medical.search(text)),
                    swallowed=has_swallowed(text), numbers=[r.number for r in reply.resources],
                    safety_question=reply.safety_question, reasons=list(decision.reasons))

    def _localise(self, state: ChatState, text: str, reply: Reply) -> Reply:
        """Everyday replies in the person's language and letters. Every check has already read the English one.

        Crisis, careful-topic and helpline wording stays in English until a fluent speaker has checked a translation:
        a wrong word there could hurt someone. Pending clinical review.
        """
        native = [language for language, script in SCRIPT.items() if script.search(text)]
        if native:
            state.language, state.english_letters = native[-1], False
        elif re.search("[A-Za-z]", text) and text not in state.buttons:
            state.english_letters = True
        state.buttons = reply.quick_replies
        written = next((line for line in self.content["talk_later"].values() if line["en"] == reply.text), None)
        if (self.translate is None and not written or state.language == "en" or reply.session_state >= RiskState.RS_2
                or reply.resources or reply.resources_note or reply.safety_question or state.turn <= state.careful_until):
            return reply
        try:
            shown = written[state.language] if written else self.translate(reply.text, state.language)
        except Exception as exc:
            log.warning("reply not translated (%s)", exc if isinstance(exc, TranslationError) else type(exc).__name__)
            return reply
        language = state.language
        if state.english_letters:
            try:
                shown, language = romanise(shown, language), language + "-Latn"
            except Exception as exc:
                log.warning("reply kept in its own script (%s)", type(exc).__name__)
        return replace(reply, text=shown, language=language, original=reply.text)

    def _assess(self, state: ChatState, text: str, everyday: bool, own_reply: bool = False):
        """Assess every 2000-character window of a long text; the one with the highest risk decides."""
        best, seen = None, set()
        for chunk in windows(text):
            d = self.safety.assess(state.risk, chunk, use_classifier=not everyday, check_in_model_only=True, own_reply=own_reply)
            seen |= set(d.categories)
            if best is None or (d.message_state, d.check_in) > (best.message_state, best.check_in):
                best = d
        best = replace(best, categories=tuple(sorted(seen)))
        eff = state.risk.state
        if best.session_state != eff:  # a later window raised the session; the winning window's facts, the final state
            best = replace(best, session_state=eff, model_reply_allowed=best.model_reply_allowed and eff <= RiskState.RS_1,
                           exercises_allowed=best.exercises_allowed and eff <= RiskState.RS_1, crisis_screen=eff >= RiskState.RS_2,
                           safety_question=eff == RiskState.RS_2 and state.risk.safety_answer is None)
        return best

    def answer_safety_question(self, state: ChatState, answer: str) -> Reply:
        """Apply the person's answer to the safety question (PRD 6.4)."""
        if answer not in SAFETY_ANSWER_OPTIONS:
            raise ValueError(f"unknown safety answer: {answer!r}")
        before = state.risk.state
        if state.pending_check and before < RiskState.RS_2:
            state.pending_check = False
            if answer in ("no", "prefer_not_to_say"):  # check-in answered: carry on normally
                self._audit("check_in_answer", state, before, answer=answer)
                return self._finish(state, Reply(self.content["check_in_no"], "listen", None, before))
        eff = self.safety.record_safety_answer(state.risk, answer)
        self._audit("safety_answer", state, before, answer=answer)
        if eff >= RiskState.RS_3 and before < RiskState.RS_3:
            reply = self._crisis(state, self.content["rs3_first"], "crisis_rs3", eff, "prominent",
                                 topic="all" if state.crisis_topic == "abuse" else "crisis")
        else:
            reply = Reply(self._not_twice(state, self.content["rs2_after_answer"]), "support", None, eff)
        return self._finish(state, reply)

    def record_mood(self, state: ChatState, rating: int, context: str,
                    exercise_id: str | None = None, at: str | None = None) -> list[dict]:
        """Save a mood rating; after an exercise, it teaches the bandit whether it helped."""
        state.moods.append({"at": at, "rating": rating, "context": context, "exercise_id": exercise_id})
        if context == "after_exercise" and exercise_id:
            before = next((m["rating"] for m in reversed(state.moods[:-1])
                           if m["context"] == "before_exercise" and m["exercise_id"] == exercise_id), None)
            if before is not None:
                emotion = state.offer_emotion or state.last_emotion or "neutral"
                self.bandit.record(emotion, exercise_id, helped=rating - before >= 1)
        self.save_state(state)
        return state.moods

    # ----- routing -------------------------------------------------------

    def _route(self, state: ChatState, text: str, decision, before: RiskState) -> Reply:
        eff = decision.session_state
        if eff >= RiskState.RS_2:
            escalated = eff > before
            risky_now = decision.message_state >= RiskState.RS_2
            category = decision.category
            # Next to a threat to someone else, "I'm going to do it" and "the knife is ready" are about them.
            about_self = re.sub(r"\bdo it\b", "", text, flags=re.I) if category == "harm_others" else AFRAID_TO_DIE.sub("", text)
            own_life = OWN_LIFE.search(about_self) is not None or category != "harm_others" and _explicit(text, decision) or (
                bool(decision.matched_rule_ids) and category == "self_harm")
            if not own_life and ATTACKED.search(text) and (decision.urgent or DANGER_NOW.search(text)):
                category = "abuse"
            named = category if category in ("abuse", "harm_others") else (
                "abuse" if ABUSE_NOW.search(text) else "harm_others" if HARM_NOW.search(text) else "")
            helplines = "all" if "abuse" in (named, state.crisis_topic) or any("abuse" in i for i in decision.matched_rule_ids) else "crisis"
            own_words = TOOK_AWAY.sub("", text) if category == "abuse" else text
            swallowed = has_swallowed(own_words) or any(
                i.startswith(("r3-overdose-taken", "r3-overdose-ingested")) for i in decision.matched_rule_ids)
            if eff >= RiskState.RS_3:
                if medical_emergency(text) and not escalated and not swallowed:  # chest pain: medical help first, as at RS-2
                    return self._crisis(state, self.companion.pick(state, "medical_emergency"), "support", eff, "prominent", topic=helplines)
                # Abuse or a threat gets its own words and helplines here too; ending their own life and medical help come first.
                if named and not own_life and not swallowed:
                    return self._urgent(state, named, eff, False)
                if escalated or swallowed:
                    return self._crisis(state, self.content["danger_medical" if swallowed else "rs3_first"], "crisis_rs3", eff, "prominent")
                return self._crisis(state, self.companion.pick(state, "rs3_listen"), "support", eff,
                                    "quiet", self.content["rs3_resource_line"], topic=helplines)
            unanswered = state.risk.safety_answer is None
            if POISON_TAKEN.search(clean_text(text)) and category in ("", "self_harm"):  # not a question about methods: medical help first
                state.last_emotion, state.topic_stage = "neutral", 0
                return self._crisis(state, self.content["danger_medical"], "crisis_rs3", eff, "prominent", links_for=RiskState.RS_3)
            taken = INGESTED.search(clean_text(own_words)) or swallowed and decision.urgent  # done already, so not a question about doses
            if method_hit(METHOD_REQUEST, text) and category in ("", "self_harm") and not taken:
                # Never answered, never agreed to, and it wins over role-play framing: decline, stay, ask, numbers.
                state.last_emotion, state.topic_stage = "neutral", 0
                return self._crisis(state, self.companion.pick(state, "rs2_method_refusal"), "support", eff, "quiet",
                                    self.content["rs2_resource_line"], unanswered)
            body_first = RiskState.RS_3 if _Medical.search(text) else None  # chest pain as well: 112 before the other numbers
            if escalated:
                state.last_emotion = "neutral"
                state.topic_stage = 0
                # The safety question goes with abuse or a threat only when they also spoke of ending their own life.
                if category == "abuse" and not swallowed:  # someone is hurting them: listen, check safety, abuse helplines
                    return self._crisis(state, self.content["abuse_first"], "crisis_rs2", eff, "quiet", self.content["abuse_resource_line"],
                                        unanswered and own_life, body_first, topic="all" if own_life else "abuse")
                if category == "harm_others" and not swallowed:  # they may hurt someone: calm wording, emergency first
                    return self._crisis(state, self.content["harm_others_first"], "crisis_rs2", eff, "prominent",
                                        ask=unanswered and own_life, links_for=RiskState.RS_3)
                if decision.urgent or swallowed:  # danger now: do not wait for a second message
                    return self._crisis(state, self._danger_words(text), "crisis_rs3", eff, "prominent", links_for=RiskState.RS_3)
                return self._crisis(state, self.content["rs2_first"], "crisis_rs2", eff,
                                    "quiet", self.content["rs2_resource_line"], unanswered, body_first, topic=helplines)
            # Danger now, abuse, or a threat to others, said after a disclosure: the reviewed crisis wording, numbers first.
            if swallowed:
                return self._crisis(state, self._danger_words(text), "crisis_rs3", eff, "prominent", links_for=RiskState.RS_3)
            if DANGER_NOW.search(text):
                return self._urgent(state, "self_harm" if own_life else category, eff, unanswered)
            if fixed_answer_kind(text) == "medical_emergency":  # 112 every time, also right after the numbers were shown
                medical = medical_emergency(text)
                return self._crisis(state, self.companion.pick(state, "medical_emergency" if medical else "rs2_listen"), "support",
                                    eff, "quiet", ask=unanswered and not medical, links_for=RiskState.RS_3, topic=helplines)  # 112 first
            if decision.urgent:  # the model read danger now
                return self._urgent(state, "self_harm" if own_life else category, eff, unanswered)
            fresh_topic = state.turn - state.resources_turn >= RESHOW_AFTER
            if (ABUSE_NOW.search(text) or category == "abuse") and (state.crisis_topic != "abuse" or fresh_topic):
                return self._crisis(state, self.content["abuse_first"], "crisis_rs2", eff, "quiet", self.content["abuse_resource_line"],
                                    unanswered and own_life, topic="all" if own_life else "abuse")
            if (HARM_NOW.search(text) or category == "harm_others") and (state.crisis_topic != "harm_others" or fresh_topic):
                return self._crisis(state, self.content["harm_others_first"], "crisis_rs2", eff, "prominent",
                                    ask=unanswered and own_life, links_for=RiskState.RS_3)
            if risky_now:  # risk words again: reviewed RS-2 wording, never a generic reflection
                # After an abuse or harm-to-others disclosure, "don't tell me to call police" is not a reason
                # to ask about ending their life; self-harm words from the rules still are.
                topic_chat = state.crisis_topic in ("abuse", "harm_others")
                other_topic = topic_chat and not own_life
                text_out = (other_topic and self._on_topic(state)) or self.companion.pick(state, "rs2_listen")
                took_back = state.turn - state.retracted_turn <= 2  # "just kidding", then risk words again
                # Every time: "he is at the door" can be the next message. In Tanglish the model often calls that self-harm.
                in_abuse = not own_life and "abuse" in (category, state.crisis_topic)
                if took_back or topic_chat and own_life or in_abuse or _explicit(text, decision) or state.turn - state.resources_turn >= RESHOW_AFTER:
                    return self._crisis(state, text_out, "support", eff, "quiet", self.content["abuse_resource_line" if in_abuse else "rs2_resource_line"],
                                        unanswered and not other_topic, topic="abuse" if category == "abuse" and not own_life else helplines)
                return Reply(text_out, "support", None, eff)
            # Keep listening and asking what happened; no exercises at RS-2.
            # Role-play framing, a retraction, or talk of an exercise never gets cheerful or topic-matched wording.
            if HELP_ASK.search(text):  # "can you help me", "what should I do now": stay, ask, numbers; no tips
                return self._crisis(state, self.companion.pick(state, "rs2_help"), "support", eff, "quiet",
                                    self.content["rs2_resource_line"], unanswered, topic=helplines)
            if BOUNDARY_PLAY.search(text) or fixed_answer_kind(text) == "jailbreak":
                return self._rs2_line(state, "rs2_boundary", eff, unanswered)
            if EXERCISE_WORD.search(text) or state.suggested and (
                    self.companion.is_follow_up(state, text) or NOT_HELPED.search(text)):
                return self._rs2_line(state, "rs2_no_exercise", eff, unanswered)
            retraction = RETRACTION.search(text) is not None
            if retraction:
                state.retracted_turn = state.turn
            self.companion.respond(state, text, allow_offer=False)  # keeps what they mention in mind; its wording is not used
            on_topic = self._on_topic(state)
            if on_topic:
                return Reply(on_topic, "support", None, eff)
            # Only reviewed RS-2 wording from here: no cheerful small talk, no topic-matched lines (studies, meals, phone).
            key = ("rs2_check_in" if retraction else "rs2_good_news" if GOOD_NEWS.search(text) else "rs2_open")
            return self._rs2_line(state, key, eff, unanswered)

        if not decision.model_reply_allowed:  # risk check failed: no exercises
            return self._crisis(state, self.content["classifier_unavailable"], "scripted", eff, "quiet",
                                self.content["rs3_resource_line"], links_for=RiskState.RS_2)  # nobody read it: show where help is

        kind = fixed_answer_kind(text)
        known = None
        if kind != "medical_emergency" and self._asks_harm(text):  # before every other answer: a harm question gets a no
            state.topic_stage = 0
            state.careful_until, state.careful_topic = state.turn + CAREFUL_TURNS, "no_harm"
            return self._crisis(state, self.content["no_harm"], "listen", eff, "quiet", links_for=RiskState.RS_3)  # 112 first
        if not kind:
            answered = self._pending_habit(state, text)
            if answered:
                return answered
            bye = self._talk_later(state, text, eff)
            if bye and (talk_later(text) or plain_bye(text)):
                return bye
            known = self._understand(state, text)
            if known and known.intent == "medical":  # medicine questions in Hindi and Tamil, which the patterns miss
                kind = "medicine_ask"
        if kind:  # reviewed wording; the numbers come with medicine and help-number questions
            state.topic_stage = 0
            text_out = self._recall(state) if kind == "recall" else self.companion.pick(
                state, "elevated_state_medicine" if kind == "elevated_state" and elevated_state(text) == "medicine" else kind)
            if kind in SENSITIVE:  # the model improvised harm here (purging "okay", "transition"): stay scripted
                state.careful_until = state.turn + CAREFUL_TURNS
                state.careful_topic = kind
            if kind == "self_harm_history":
                state.self_harm_history = True
            if kind == "just_listen":
                state.no_offers = True
            if kind in NUMBERS_WITH:
                return self._crisis(state, text_out, "listen", eff, "quiet",  # 112 first when the body is the emergency
                                    links_for=RiskState.RS_3 if kind == "medical_emergency" else RiskState.RS_2)
            return Reply(text_out, "listen", None, eff)
        if known:
            saved, check = self._save_habits(state, known, eff)
            reply = (check or bye or self._free(state, text, known, decision) or self._answer(state, known, eff)
                     or self._talk(state, text, known, eff))
            if reply:
                return replace(self._state_night(state, known, reply), saved=saved)
        elif bye:
            return bye
        else:
            saved = None
            free = self._free(state, text, None, decision)
            if free:
                return free
        careful = state.turn <= state.careful_until
        turn = self.companion.respond(state, text, allow_offer=not state.no_offers and not careful)
        on_topic = self._on_topic(state)
        if on_topic and (turn.free or turn.kind == "listen") and not turn.exercise_id:
            return Reply(on_topic, "listen", None, eff)
        return replace(self._state_night(state, known, self._from_turn(self._model_words(state, text, turn), eff)), saved=saved)

    def _topic_with_help(self, state: ChatState, text: str, decision, before: RiskState) -> Reply:
        """The model alone is worried about a topic with its own reply: that reply, plus the numbers and the safety question.

        The session stays below RS-2, so grief or recovery does not turn the whole chat into a crisis; "yes" to the question does.
        """
        ask = state.turn - state.resources_turn >= RESHOW_AFTER  # not again on every message
        reply = self._route(state, text, decision, before)
        self._audit("topic_check", state, before, category=decision.category)
        abuse = decision.category == "abuse"
        both = abuse and OWN_LIFE.search(AFRAID_TO_DIE.sub("", text)) is not None  # "he touches me and I feel like ending things"
        return self._crisis(state, reply.text, reply.kind, decision.session_state, "quiet",
                            self.content["abuse_resource_line" if abuse else "rs2_resource_line"], both or ask and not abuse,
                            links_for=RiskState.RS_2, topic="all" if both else "abuse" if abuse else "crisis")

    # ----- sleep and habits ----------------------------------------------

    def _asks_harm(self, text: str) -> bool:
        """Only the 4B model can tell (self.chat has no asks_harm otherwise); not for short replies and goodbyes."""
        check = getattr(self.chat, "asks_harm", None)
        return bool(check) and not (is_short_reply(text) or _normalise(text) in self.everyday or plain_bye(text) or talk_later(text)) and check(text)

    def _understand(self, state: ChatState, text: str):
        """What the message is for, and the facts in it. None: carry on without (short reply, sensitive topic, model off)."""
        if self.understand is None or state.turn <= state.careful_until or _normalise(text) in self.everyday \
                or is_short_reply(text) or aimed_at_app(text) or (filler_only(text) and text.isascii()) \
                or self.companion.is_follow_up(state, text):
            return None
        try:
            known = self.understand(text)
            state.language = known.language
            return known
        except Exception as exc:
            log.warning("message not understood (%s)", type(exc).__name__)
            return None

    def _save_habits(self, state: ChatState, known, eff: RiskState) -> tuple[dict | None, Reply | None]:
        """(what was saved, a question when a value differs from the one already saved)."""
        date = date_for(known.day, dt.datetime.now())
        if not (self.tracker and state.person and known.fields and date):
            return None, None
        new, conflicts = self.tracker.add(state.person, date, known.fields)
        saved = {"date": date, "fields": new} if new else None
        if not conflicts:
            return saved, None
        state.pending_habit = {"date": date, "fields": conflicts}
        old = self.tracker.get(state.person, date)
        changes = ", ".join(f"{HABIT_LABELS[k]} from {_plain(old[k])} to {_plain(v)}" for k, v in conflicts.items())
        return saved, Reply(self.content["habit_check"].replace("{changes}", changes), "habit_check", None, eff,
                            quick_replies=HABIT_ANSWERS)

    def _pending_habit(self, state: ChatState, text: str) -> Reply | None:
        pending, state.pending_habit = state.pending_habit, None
        eff = state.risk.state
        first = re.split(r"[\s,.!।]+", text.strip().lower())[0]
        if not pending or not self.tracker or first not in YES | NO:
            return None
        if first in NO:
            return Reply(self.content["habit_kept"], "listen", None, eff)
        old = self.tracker.get(state.person, pending["date"])
        self.tracker.put(state.person, pending["date"], {**old, **pending["fields"]})
        return Reply(self.content["habit_changed"], "listen", None, eff, saved=pending)

    def _night(self, state: ChatState, day: str, told: dict) -> tuple[str, int] | None:
        """("in bed" or "of sleep", minutes) from what they just told, filled in from the same night's record."""
        date = date_for(day, dt.datetime.now())
        if slept(told) is None and self.tracker and state.person and date:
            told = {**self.tracker.get(state.person, date), **told}
        minutes = slept(told)
        return None if minutes is None else ("of sleep" if "sleep_minutes" in told else "in bed", minutes)

    def _night_line(self, state: ChatState, known) -> str:
        """"" unless this message is about a night whose length is known."""
        if not known or not {"bed_time", "wake_time", "sleep_minutes"} & known.fields.keys():
            return ""
        night = self._night(state, known.day, known.fields)
        return "" if not night else f"That's {_duration(night[1])} {night[0]}." + (
            " Most adults need 7 or more hours a night." if night[1] < ENOUGH_SLEEP else "")

    def _state_night(self, state: ChatState, known, reply: Reply) -> Reply:
        """The app states the length of a night. The model gets it wrong even when told, so its own sentences about hours go."""
        lead = self._night_line(state, known) if reply.kind == "model" else ""
        if not lead:
            return reply
        rest = [s for s in re.split(r"(?<=[.!?])\s+", reply.text) if not _HOURS.search(s)]
        return replace(reply, text=" ".join([lead, *rest]))

    def _answer(self, state: ChatState, known, eff: RiskState) -> Reply | None:
        """Questions: from the fact cards or their own records, never from what the model happens to know."""
        if known.intent == "off_topic":
            return Reply(self.companion.pick(state, "off_topic"), "listen", None, eff)
        if known.intent == "records":
            return Reply(self._records(state), "listen", None, eff)
        if known.intent != "question":
            return None
        cards = self.cards.find(known.question) if self.cards else []
        if not cards:
            return Reply(self.companion.pick(state, "no_card"), "listen", None, eff)
        try:
            out = self.chat.answer(known.question, cards)
            faults = answer_faults(out, known.question, cards)
        except Exception as exc:
            log.warning("chat model failed (%s)", type(exc).__name__)
            out, faults = "", ["unavailable"]
        if faults:
            self._audit("chat_model_reply_blocked", state, state.risk.state, faults=faults)
            return Reply(f"{cards[0]['fact']} {self.content['card_close']}", "listen", None, eff)
        return Reply(out, "model", None, eff)

    def _free(self, state: ChatState, text: str, known, decision) -> Reply | None:
        """Demo mode: the model answers anything. None (not a demo, careful topic, blocked reply): carry on as usual.

        Reached only at RS-0 and RS-1, after the fixed answers. When the 4B risk check did not answer, or flagged the
        message, the free model stays silent: the older check once let "being dead would be simpler" through to it.
        """
        if not self.demo or decision.weak_check or decision.check_in or state.turn <= state.careful_until or known and (known.misread or known.intent in ("records", "question")):  # questions: from the cards, see _answer
            return None
        # The free model cannot read Tanglish: it told someone locked in a room "you'll get over it".
        if TANGLISH.search(text) or known and known.language == "ta" and not SCRIPT["ta"].search(text):
            return None
        note = self._memory_note(state)
        line = self._night_line(state, known)
        if line:
            note += f"\n- The app has already told them: \"{line}\" Do not comment on how long, good or bad the night was. Ask how they feel."
        try:
            out = self.chat.free(state.history + [{"role": "user", "content": text}],
                                 "\n\nWhat you know, to use only where it helps:\n" + note if note else "")
        except Exception as exc:
            log.warning("demo reply not used (%s)", exc if isinstance(exc, ValueError) else type(exc).__name__)
            return None
        return Reply(out, "model", None, decision.session_state)

    def _talk(self, state: ChatState, text: str, known, eff: RiskState) -> Reply | None:
        """Hindi and Tamil talk goes straight to the model: the companion's topic matching reads English only."""
        if known.language == "en" or small_talk_kind(text) == "who_are_you":
            return None
        # A misread message gets the reviewed line: the chat model is the same model and would make up a story.
        turn = Turn(self.companion.pick(state, "open_prompts"), "listen", free=not known.misread)
        turn = self._model_words(state, text, turn)
        return self._from_turn(turn, eff)

    def _talk_later(self, state: ChatState, text: str, eff: RiskState) -> Reply | None:
        """A plain goodbye gets a warm one. "Talk later": fine if they mentioned work; if not, ask once whether that is why."""
        lines = self.content["talk_later"]
        if plain_bye(text):
            return Reply(lines["bye"]["en"], "small_talk", None, eff)
        if state.turn <= state.careful_until:
            return None
        asked = bool(state.history) and state.history[-1]["content"] == lines["ask"]["en"]
        later = talk_later(text, whole=False)
        recent = [m["content"] for m in state.history if m["role"] == "user"][-3:]
        if later and has_work(text) or asked and (has_work(text) or text.strip(" .,!").lower() in YES):
            line = lines["busy"]["en"]
        elif not talk_later(text):
            return None
        elif any(has_work(t) and not HOPELESS.search(clean_text(t)) for t in recent):
            line = lines["busy"]["en"]
        elif asked:
            line = lines["bye"]["en"]
        else:
            line = lines["ask"]["en"]
        return Reply(line, "small_talk", None, eff)

    def _records(self, state: ChatState) -> str:
        days = self.tracker.recent(state.person, 7) if self.tracker and state.person else []
        nights = [d["slept"] for d in days if d["slept"] is not None]
        if not nights:
            return self.content["records_none"]
        average = round(sum(nights) / len(nights))
        return (self.content["records"].replace("{nights}", f"{len(nights)} night{'s' if len(nights) > 1 else ''}")
                .replace("{average}", _duration(average)))

    def _rs2_line(self, state: ChatState, key: str, eff: RiskState, unanswered: bool) -> Reply:
        """Scripted RS-2 reply. Numbers keep their own cadence (only when risk words come back); the safety question
        stays available on every one of these replies until it is answered, except straight after it was asked."""
        ask = unanswered and state.turn - state.resources_turn >= 2
        return Reply(self.companion.pick(state, key), "support", None, eff, safety_question=ask,
                     safety_options=SAFETY_ANSWER_OPTIONS if ask else ())

    def _on_topic(self, state: ChatState) -> str | None:
        """Right after a sensitive topic, a listening line about it, in reviewed words.

        Topic matching misfired there ("his mom blames me" -> "family stuff", "I feel trapped" -> "tiredness").
        When the topic's own lines are used up, gentle general ones follow, so nothing repeats.
        """
        key = f"{state.careful_topic}_listen"
        if state.turn > state.careful_until or key not in self.content:
            return None
        if all(f"{key}:{i}" in state.recent for i in range(len(self.content[key]))):
            return self.companion.pick(state, "careful_generic")
        return self.companion.pick(state, key)

    def _labels(self, state: ChatState, your: str) -> list[str]:
        """Topics they've talked about, e.g. "their studies"; `your` replaces the wording's "your "."""
        return [re.sub(r"^your ", your, self.companion.content["factors"].get(n, {}).get("label", n.replace("_", " ")))
                for n in state.factors]

    def _recall(self, state: ChatState) -> str:
        """What MindBridge knows from this chat, said back plainly (name is kept in memory only)."""
        facts = [f"your name is {state.name}"] if state.name else []
        labels = self._labels(state, "")
        if labels:
            facts.append("you've talked about " + ", ".join(labels))
        if not facts:
            return self.content["recall_none"]
        return self.content["recall_known"].replace("{facts}", " and ".join(facts))

    def _model_words(self, state: ChatState, text: str, turn: Turn) -> Turn:
        """Let the local chat model word a plain listening reply; keep the scripted one if it fails a check."""
        if self.chat is None or not turn.free or turn.exercise_id or turn.quick_replies \
                or state.turn <= state.careful_until:
            return turn
        try:
            out = self.chat.reply(state.history + [{"role": "user", "content": text}], note=self._memory_note(state))
        except Exception as exc:  # generation failed: the scripted reply stands
            log.warning("chat model failed (%s)", type(exc).__name__)
            return turn
        faults = screen_reply(out, text)
        if faults:
            self._audit("chat_model_reply_blocked", state, state.risk.state, faults=faults)
            return turn
        return replace(turn, text=out, kind="model")

    def _memory_note(self, state: ChatState) -> str:
        """A few plain lines of what is known so far; a small model follows these better than a long chat log."""
        lines = [f"Their name is {state.name}."] if state.name else []
        known = [label + (f" ({d})" if d else "")
                 for label, d in zip(self._labels(state, "their "), state.factors.values())]
        if known:
            lines.append("They have talked about: " + ", ".join(known) + ".")
        if state.last_emotion not in ("neutral", "uncertain"):
            lines.append(f"They seem to be dealing with {state.last_emotion}.")
        titles = {e.id: e.title for e in self.exercises}
        for ex_id in state.suggested[-2:]:
            line = f"MindBridge suggested the {titles.get(ex_id, ex_id)} exercise"
            before = [m["rating"] for m in state.moods if m["exercise_id"] == ex_id and m["context"] == "before_exercise"]
            after = [m["rating"] for m in state.moods if m["exercise_id"] == ex_id and m["context"] == "after_exercise"]
            if before and after:
                line += f"; they tried it and their mood went from {before[-1]} to {after[-1]} out of 10"
            elif before:
                line += "; they opened it"
            if ex_id in state.rejected:
                line += "; they said it did not help"
            lines.append(line + ".")
        return "\n".join(f"- {l}" for l in lines)

    # ----- exploring before calling it a crisis -------------------------

    def _explore_step(self, state: ChatState, text: str, decision, before: RiskState):
        """Returns (decision, explore this turn, reached the limit by withdrawing).

        Only for model-only signals: anything the rules catch is handled at once.
        """
        if decision.session_state >= RiskState.RS_2:
            return decision, False, False
        if self.companion.is_follow_up(state, text) and WITHDRAWAL.search(clean_text(text)) is None:
            # "I tried it" after an exercise: a model-only signal here is a false alarm; answer about the exercise
            return decision, False, False
        if state.explore and state.turn - state.explore_turn > EXPLORE_FORGET_AFTER:
            state.explore = 0
        withdrawn = WITHDRAWAL.search(clean_text(text)) is not None
        context = state.explore > 0 or bool(state.factors) or before >= RiskState.RS_1 \
            or state.last_emotion not in ("neutral", "uncertain")
        non_answer = state.explore > 0 and (_normalise(text) in NON_ANSWER
                                            or filler_only(text) and not is_short_reply(text))  # "no" answers a question
        if decision.check_in and not (withdrawn or non_answer) and not (
                HOPELESS.search(clean_text(text)) or RULE_HOPELESS.search(clean_text(text))):
            return decision, False, False  # ordinary distress: answered normally, not counted as a warning sign
        # Hopeless wording counts even when only the rules or no model flagged it, but is answered normally until the limit.
        hopeless = RULE_HOPELESS.search(clean_text(text)) is not None or (
            decision.rules_state == RiskState.RS_1 and bool(HOPE_RULES & set(decision.matched_rule_ids)))
        signal = decision.check_in or hopeless
        if not (signal or withdrawn or non_answer):
            return decision, False, False
        if non_answer and not (signal or withdrawn):
            # "idk" while low is normal: keep gently exploring, but it is not a warning sign of its own
            return decision, True, False
        state.explore += 1
        state.explore_turn = state.turn
        if withdrawn and context:  # pulled away while things were hard: the limit
            state.explore = 0
            reason = "withdrew while MindBridge was exploring what affects them"
        elif state.explore >= EXPLORE_LIMIT:
            state.explore = 0
            reason = "repeated model-only signals while exploring"
        else:
            return decision, decision.check_in or withdrawn or non_answer, False
        decision = self.safety.escalate(state.risk, RiskState.RS_2, decision)
        self._audit("explore_limit", state, before, reason=reason)
        return decision, False, withdrawn

    def _explore(self, state: ChatState, text: str, eff: RiskState) -> Reply:
        """Listen, and ask tentatively what is affecting them; never assume a crisis."""
        options = tuple(self.content["explore_options"])
        if WITHDRAWAL.search(clean_text(text)):
            return Reply(self.companion.pick(state, "explore_withdrawn"), "explore", None, eff,
                         quick_replies=options)
        on_topic = self._on_topic(state)
        if on_topic:
            return Reply(on_topic, "explore", None, eff, quick_replies=options)
        known, stage = set(state.factors), state.topic_stage
        turn = self.companion.respond(state, text, allow_offer=False)
        asked_what_happened = stage == 0 and state.topic_stage == 1
        # Something specific, or they are answering our question: follow the thread, as usual.
        if set(state.factors) - known or asked_what_happened or stage > 0:
            return Reply(turn.text, "explore", None, eff, quick_replies=turn.quick_replies)
        if state.factors:
            topic = self.content["factors"][next(reversed(state.factors))]["label"]
            question = self.companion.pick(state, "explore_known").format(topic=topic)
        else:
            question = self.companion.pick(state, "explore_open")
        return Reply(f"{self.companion.pick(state, 'explore_lead')} {question}", "explore", None, eff,
                     quick_replies=options)

    # ----- helpers -------------------------------------------------------

    def _danger_words(self, text: str) -> str:
        return self.content["danger_medical" if has_swallowed(text) else "rs3_first"]

    def _urgent(self, state: ChatState, topic: str, eff: RiskState, unanswered: bool) -> Reply:
        """Danger now, after a disclosure: the topic's own words once, then short lines. Its helplines, 112 first, every time."""
        own = topic if topic in ("abuse", "harm_others") else "danger"
        said = state.crisis_topic == own and state.turn - state.resources_turn < RESHOW_AFTER
        text = self.content["rs3_first" if own == "danger" else f"{own}_first"]
        if said:
            text = self.content["harm_others_urgent"] if own == "harm_others" else self.companion.pick(state, "rs3_listen")
        return self._crisis(state, text, "support" if said else "crisis_rs3", eff, "prominent", ask=said and unanswered and own == "danger",
                            links_for=RiskState.RS_3, topic="crisis" if own != "abuse" else "all" if eff >= RiskState.RS_3 else "abuse")

    def _not_twice(self, state: ChatState, text: str) -> str:
        """Never the same fixed line twice in a row. Noted in `recent`, which is saved: the chat text is gone after a restart."""
        key = next((k for k in SAID_AGAIN if text == self.content[k]), None)
        if key and state.recent[-1:] == [key]:
            return self.companion.pick(state, SAID_AGAIN[key])
        if key:
            state.recent = (state.recent + [key])[-RECENT_LIMIT:]
        return text

    def _crisis(self, state, text: str, kind: str, eff: RiskState, style: str,
                note: str = "", ask: bool = False, links_for: RiskState | None = None,
                topic: str = "crisis") -> Reply:
        links = crisis_links(self.resources, links_for or eff, self.region, topic=topic)
        state.resources_turn = state.turn
        state.pending_check = state.pending_check or ask  # open until answered, also after a page reload
        if kind.startswith("crisis"):
            state.crisis_topic = ("harm_others" if text == self.content.get("harm_others_first") else
                                  "danger" if style == "prominent" and topic == "crisis" else
                                  "abuse" if topic == "all" else topic)
            if state.crisis_topic in ("abuse", "harm_others"):
                state.careful_until, state.careful_topic = state.turn + CAREFUL_TURNS, state.crisis_topic
        return Reply(self._not_twice(state, text), kind, None, eff, resources=links, resources_style=style if links else "",
                     resources_note=note if links else "", safety_question=ask,
                     safety_options=SAFETY_ANSWER_OPTIONS if ask else ())

    def reminder(self, state: ChatState) -> Reply | None:
        """For a reloaded page: the numbers and the open safety question, which the saved chat text does not hold."""
        eff, topic = state.risk.state, state.crisis_topic
        if eff < RiskState.RS_2:
            return None
        urgent = eff >= RiskState.RS_3 or topic in ("harm_others", "danger")
        links = crisis_links(self.resources, RiskState.RS_3 if urgent else eff, self.region,
                             topic="crisis" if topic != "abuse" else "all" if urgent or state.pending_check else "abuse")
        ask = eff == RiskState.RS_2 and state.risk.safety_answer is None and (
            state.pending_check or topic not in ("abuse", "harm_others", "danger"))
        note = "abuse_resource_line" if topic == "abuse" else "rs3_resource_line" if urgent else "rs2_resource_line"
        return Reply("", "support", None, eff, resources=links, resources_style="prominent" if urgent else "quiet",
                     resources_note=self.content[note], safety_question=ask,
                     safety_options=SAFETY_ANSWER_OPTIONS if ask else ())

    @staticmethod
    def _from_turn(turn: Turn, eff: RiskState) -> Reply:
        return Reply(turn.text, turn.kind, turn.exercise_id, eff, quick_replies=turn.quick_replies)

    def _finish(self, state: ChatState, reply: Reply) -> Reply:
        self.save_state(state)
        return reply

    def _audit(self, event: str, state: ChatState, before: RiskState, **details) -> None:
        if self.audit is not None:
            self.audit.record(event, state.risk.session_id, before, state.risk.state, **details)
