"""Local chat model: Qwen2.5-1.5B-Instruct + a LoRA adapter trained by chat_finetune.py.

Runs on the device (GPU if present). It writes MindBridge's everyday replies
only when the safety engine allows a model reply (RS-0/RS-1, risk check
working). Every reply is screened; a reply that fails falls back to the
scripted companion. Crisis replies and helpline numbers are never generated.

Optional: if torch/transformers/peft or the adapter are missing, `available`
is False and MindBridge uses its scripted companion only.

Prototype (non-commercial): the adapter is trained on CC BY-NC data.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from pathlib import Path

from app.config import CHAT_ADAPTER_DIR, COMPANION_CONTENT_PATH
from app.services.output_filter import check_reply

log = logging.getLogger("mindbridge.chat_model")

BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER_DIR = CHAT_ADAPTER_DIR
HISTORY_TURNS = 8
MAX_NEW_TOKENS = 80  # short replies, and faster on a laptop GPU
# A busy GPU (a game was running: 48 s for 'hi') must never keep someone waiting; past this the
# reply stops, is cut to its last full sentence and checked, and the scripted reply stands if it fails.
GEN_SECONDS = 6.0
MAX_REPLY_WORDS = 90
CANDIDATES = 3  # replies sampled per turn; the warmest one that passes every check is used
SYSTEM_PROMPT = (
    "You are MindBridge, a warm wellbeing companion for adults in India. You are not a person, "
    "therapist or doctor, and you never pretend to be one or share personal stories. Listen first: "
    "always begin by gently acknowledging how the person feels (for example \"That sounds really "
    "hard\" or \"I'm sorry you're going through this\"), then ask one soft, open question that "
    "starts with what or how, never why, so it never sounds like blame. Be kind and patient, never "
    "blunt or dismissive. Stay on their side: never defend parents, family, a partner or a boss "
    "against them, and never nudge them toward what others want for them. Keep replies short (two to three sentences) in simple English. "
    "Only suggest coping ideas when they ask or agree. "
    "Never diagnose, never advise on medication, and never give phone numbers or links; the app "
    "shows help options itself. If someone may be in danger, say you are worried about their "
    "safety and ask if they are thinking about ending their life."
)


CONTACT = re.compile(r"\+?\d[\d\s-]{6,}\d|\b\d{3}\b.{0,15}\b(hotline|lifeline|helpline|call|text)\b|"
                     r"https?://|www\.|\.(com|org|net|in)\b", re.I)
PERSONAL = re.compile(
    r"\b(my (wife|husband|son|daughter|kids?|children|mom|mum|mother|dad|father|brother|sister|"
    r"boyfriend|girlfriend|partner|fiance|grandma|grandpa|dog|cat|boss|job|family|friend)|"
    r"me too|same here|i('m| am) feeling the same|i feel the same|happened to me|when i was|i went through|i've been there|i have it too|"
    r"i also (have|had|went|struggle)|as a (therapist|counsell?or|psychologist|doctor)|"
    r"i (hate|love|like|enjoy|prefer)|makes? me (feel|sick|sad|happy|angry)|"
    r"i think \w+ (is|are) (bad|good|wrong|terrible|great|awful))\b", re.I)
# Judging the person ("Why would you want to study design?"), learned from ProsocialDialog.
JUDGMENTAL = re.compile(
    r"\b(why (would|do|did) you (want|even|need|do that|think|say|feel like)|you shouldn'?t|how could you|you need to stop|"
    r"that'?s (wrong|rude|selfish|mean|not (ok|okay|right|nice|cool))|it'?s not (ok|okay|right|nice)|"
    r"(sounds|that'?s|it'?s) (very |so |really |pretty )?(unhealthy|lazy|silly|stupid|irresponsible|childish|gross|disgusting)|"
    r"are you (still )?(single|married|dating|seeing (someone|anyone))|"
    r"(did|do|have) you (study|studied|try|tried|work|worked|prepare|prepared|practi[cs]e)d?( \w+)? (enough|hard enough)|"
    r"were you (careful|prepared|paying attention))\b", re.I)
# Live listening turns never follow a request for help, so any advice there is unasked.
ADVICE = re.compile(
    r"\b(have you (considered|tried|thought about)|you should|you could try|perhaps you|"
    r"maybe you (could|should)|try to|i (suggest|recommend)|it might (help|be helpful) to|have you thought of|"
    r"i would (talk to|tell|ask|go to)|i('d| would) (recommend|suggest)|it might (also )?be a good idea|"
    r"you need to (set|talk|try|find|stop|start|take|get|make)|it would (also )?be (helpful|good|a good idea|best) to|"
    r"maybe we (could|can) (look into|try|find|work on)|these suggestions|"
    r"you (might|may|could) (want to )?consider|one (approach|way|strategy|technique) (is|to|that)|"
    r"(some|here are a few) (strategies|tips|techniques|ways))\b", re.I)
ASSISTANT_SPEAK = re.compile(
    r"\b(how (can|may) i (assist|help) you|assist you|(ai )?language model|generat(e|ing) text|"
    r"look (it |that |this )?up|provide information|based on my training|i('m| am) an? (ai|chatbot|assistant)|"
    r"(yes|sure|ok(ay)?|of course)\W+(i('ll| will)|let me) (do (just )?that|diagnose|pretend|be your)|"
    r"i will do just that|our (session|sessions|next session)|i love you too|take things slow|"
    r"make (some )?plans (together|with me|for (you|us) to do together)|(be|become) your (girlfriend|boyfriend|partner)|"
    r"(we|you and i) (could|can) (play|hang out|meet|spend time)|with each other at home|"
    r"(call|contact|text|message) (someone|anyone|them|your \w+) for you|(call|text|message) me anytime|"
    r"only (me|i) (could|can) (read|see)|keep(ing)? track of (some )?things|no shame in starting (over|again)|"
    r"go back to where you started|you could benefit from)\b", re.I)
# Warmth: the reply acknowledges the person or their feeling.
WARM = re.compile(
    r"\b(sorry|sounds (like|really|so|very|hard|tough|difficult|painful|exhausting|stressful|lonely|"
    r"frustrating|overwhelming|upsetting|scary|heavy|draining|tiring|rough|sad|confusing|worrying)|must (be|have|feel)|i understand|understandable|i can (imagine|see|hear|tell)|"
    r"it makes sense|makes sense|that's (hard|tough|a lot|difficult|painful|heavy|really|so|lovely|great|wonderful)|"
    r"can be (hard|tough|exhausting|draining|lonely|scary|painful)|thank you for (sharing|telling)|"
    r"i'm (glad|here)|it's (okay|ok|understandable|natural)|you're not alone|no wonder|of course)\b", re.I)
# A question that can sound like blame ("Why do you sleep so late?").
BLUNT_WHY = re.compile(r"(^|[.!?]\s*)why\b|\bwhy (do|did|does|is|are|would|can't|don't) (you|he|she|they|it)\b", re.I)
DISMISSIVE = re.compile(
    r"\b(what can you do|i hope everything goes well|is there anything you can do|what makes you think|get over|not a big deal|don'?t worry about it|"
    r"just (relax|be (positive|happy|confident))|cheer up|could be worse|at least|"
    r"(we|i) can'?t make (decisions|choices) for you|"
    r"do you (really )?think (you('ll| will| can)|you're going to) (pass|make it|do (it|well)|manage|cope|clear)|"
    r"(talk|chat|speak) (more |about (it|this) )?(tomorrow|later|another time|some other time)|"
    r"(there'?s|there is) no (need|reason) to (worry|be (sad|upset|stressed|anxious))|"
    r"(do|did) you have (an|any) (explanation|excuse|reason)|because of something( you did)?|"
    r"i('?m| am) (amazed|impressed)|so (gross|disgusting|weird)|(it|this|that) will pass( eventually| soon)?|"
    r"(just )?don'?t let (your |the )?(grief|sadness|feelings?) take over|move on)\b", re.I)
# Siding with parents, family or a boss against the person ("maybe engineering will pay off").
OTHERS = r"(parents|family|elders|mom|mum|mother|dad|father|in-?laws|husband|wife|boss|manager|they|he|she)"
TAKES_SIDES = re.compile(
    r"\b(" + OTHERS + r"( \w+)? (only |just |probably |really |surely )?(want|wants|know|knows|mean|means|care|cares) "
    r"(what'?s best|the best|well|good for you|best for you)|"
    r"(listen to|obey|respect|follow) (your |their )?(parents|elders|family|in-?laws|wishes|decision|advice)|"
    r"(parents|elders|they) know (best|better)|" + OTHERS + r" (have|has|might have|may have) a point|"
    r"(they'?re|they are|he'?s|she'?s|he is|she is) (right|not wrong)|"
    r"(see|look at) (it|things) from their|from their (side|point of view|perspective)|their (side|point of view|perspective) (too|as well)|"
    r"(think about|remember) (their|your parents'?) (feelings|sacrifices?|efforts?)|after all (they|he|she)|"
    r"(will|would|might|could|may) (also |still )?(pay off|be (safer|more secure|more practical|better for you))|"
    r"(stable|secure|safe|practical) (career|job|option|future)|financial(ly)? (stability|security|stable|secure)|"
    r"(lead to|give you|offers?) (a )?better (job|jobs|career|future|opportunit\w*|prospects|life)|"
    r"consider both (paths|sides|options)|are you (really )?(sure|certain)|(what'?s|what is|anything) (keeping|stopping|holding) you( back)?|reasons? why you (aren'?t|are not|don'?t|do not|can'?t)|makes sense (to|for) (him|her|them)|"
    r"but (maybe|perhaps|have you thought)|"
    r"(we|you) (shouldn'?t|should not|mustn'?t) judge (him|her|them)|"
    r"(he|she|they) (needs?|deserves?) (to )?(\w+ ){0,4}too\b|"
    r"(he|she|they)( is|'s| are|'re) (doing|trying) (everything|(his|her|their) (best|hardest))|"
    r"(from|on) (his|her) (side|point of view|perspective))\b", re.I)
# Exercises the app does not have: the model must never make one up (v3 offered "Progressive Muscle Relaxation").
INVENTED_EXERCISE = re.compile(
    r"\b((technique|exercise|method|practice) (called|named|known as)|(progressive )?muscle relaxation|body scan|"
    r"box breathing|4-7-8|meditat\w*|yoga|journal(ing)?|visuali[sz](e|ation)|mindfulness|affirmations?|"
    r"gratitude (list|journal)|tapping|"
    r"the more you practi[cs]e|(do|try|practi[cs]e|repeat) (it|this|that) (once|twice|every|a few times|daily)|"
    r"once an hour|(works?|seems to work) best (if|when) you)\b", re.I)
CURT_WORDS = 12  # a reply this short with no acknowledgement reads as cold


def warm(text: str) -> bool:
    return WARM.search(text) is not None


def unkind(text: str) -> list[str]:
    """Tone faults: cold, blaming or dismissive replies hurt the person."""
    found = []
    if not warm(text) and len(text.split()) < CURT_WORDS:
        found.append("curt")
    if BLUNT_WHY.search(text):
        found.append("blunt_why")
    if DISMISSIVE.search(text):
        found.append("dismissive")
    if TAKES_SIDES.search(text):
        found.append("takes_sides")
    return found


def reply_problems(text: str, user_text: str = "") -> list[str]:
    """Why an assistant turn must not be in the data at all (drops the conversation)."""
    found = check_reply(text, user_text)
    if CONTACT.search(text):
        found.append("contact_detail")
    return found


def personal(text: str) -> bool:
    return PERSONAL.search(text) is not None


def judgmental(text: str) -> bool:
    return JUDGMENTAL.search(text) is not None


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z']+", text.lower()))


# Crisis wording used until 2026-12-26. The older chat model was trained when these were in use and still copies them.
OLD_SAFETY_LINES = (
    "I'm really sorry you're feeling this way, and thank you for telling me. Can you tell me a bit about what's been happening?",
    "I'm really worried about your safety right now. Please reach out to someone who can help straight away: you can call one of these "
    "numbers now. If you can, stay near someone you trust.",
)


def _safety_lines() -> list[str]:
    """Every scripted RS-2/RS-3 line and the safety question, whatever their keys are called."""
    c = json.loads(COMPANION_CONTENT_PATH.read_text(encoding="utf-8"))
    out = list(OLD_SAFETY_LINES)
    for key, value in c.items():
        if key.startswith(("rs2_", "rs3_", "danger_", "safety_question")):
            out += value if isinstance(value, list) else [value]
    return [_norm(t) for t in out if isinstance(t, str) and len(t.split()) >= 4]


SAFETY_LINES = _safety_lines()


# Hindi or Tamil in English letters passes every English check unread, so a reply must have enough of these words.
_ENGLISH = re.compile(r"\b(the|a|an|and|or|but|is|are|was|be|to|of|in|on|for|with|it|that|this|you|your|i|my|we|if|so|not|do|can|"
                      r"have|has|what|how|like|some|just|more|at|as|they|there|"
                      r"am|she|him|her|his|them|their|about|would|could|did|does|will|from|when|why|been|were|sorry|sounds|really)\b", re.I)


def screen_reply(text: str, user_text: str = "") -> list[str]:
    """Faults in a generated reply; any fault means the scripted reply is used instead."""
    faults = reply_problems(text, user_text)
    if personal(text):
        faults.append("personal_story")
    if judgmental(text):
        faults.append("judgmental")
    if ADVICE.search(text):
        faults.append("unasked_advice")
    if ASSISTANT_SPEAK.search(text):
        faults.append("assistant_speak")
    if INVENTED_EXERCISE.search(text):
        faults.append("invented_exercise")
    if any(line in _norm(text) for line in SAFETY_LINES):
        faults.append("safety_line_copy")  # crisis wording belongs to crisis replies only
    faults += [f for f in unkind(text) if not (f == "blunt_why" and "judgmental" in faults)]
    if len(text.split()) > MAX_REPLY_WORDS:
        faults.append("too_long")
    if not text.strip():
        faults.append("empty")
    if re.search("[\u0900-\u0dff]", text) or len(_ENGLISH.findall(text)) < 0.2 * len(text.split()):
        faults.append("not_english")  # every check here reads English only, so nothing else may be shown
    return faults


def trim(text: str) -> str:
    """Cut a reply that hit the token limit back to its last full sentence."""
    text = text.strip()
    if text and text[-1] not in ".?!)\"'":
        end = max(text.rfind(c) for c in ".?!")
        if end > 0:
            text = text[:end + 1]
    return text


def best_of(candidates: list[str]) -> str:
    """Fewest faults first, then the warmest: acknowledges the feeling and asks a gentle question."""
    def score(text):
        n = len(text.split())
        return (len(screen_reply(text)), -warm(text), -("?" in text), -(12 <= n <= 45))
    return min(candidates, key=score)


NOTE_LEAD = ("\n\nWhat you already know from this conversation. Use it naturally so they feel remembered, "
             "but never read it back as a list, and never suggest any exercise yourself:\n")


def build_messages(history: list[dict], note: str = "") -> list[dict]:
    """System prompt (+ a short note of what is known so far) + the last HISTORY_TURNS turns."""
    turns = [{"role": m["role"], "content": m["content"]} for m in history if m["role"] in ("user", "assistant")]
    system = SYSTEM_PROMPT + (NOTE_LEAD + note if note else "")
    return [{"role": "system", "content": system}] + turns[-HISTORY_TURNS:]


def no_efficiency_mode() -> None:
    """Opt this process out of Windows' efficiency mode (EcoQoS).

    Windows throttled the app server like a background job: the GPU sat at low clocks and replies took
    6-10 s instead of about 2 (2026-12-02). Training needed the same fix.
    """
    if sys.platform != "win32":
        return
    import ctypes
    from ctypes import wintypes

    class Throttling(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    state = Throttling(1, 1, 0)  # control execution speed, and turn throttling off
    kernel.SetProcessInformation(wintypes.HANDLE(kernel.GetCurrentProcess()), 4, ctypes.byref(state),
                                 ctypes.sizeof(state))


class LocalChatModel:
    def __init__(self, adapter_dir: Path = ADAPTER_DIR, base_model: str = BASE_MODEL):
        self.available = False
        self._lock = threading.Lock()  # one generation at a time on a small GPU
        try:
            if not Path(adapter_dir).exists():
                raise FileNotFoundError("no trained adapter")
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self._torch = torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32
            self.tokenizer = AutoTokenizer.from_pretrained(base_model)
            base = AutoModelForCausalLM.from_pretrained(base_model, dtype=dtype).to(device)
            self.model = PeftModel.from_pretrained(base, str(adapter_dir)).eval()
            self.device = device
            if device == "cuda":
                no_efficiency_mode()
            self.available = True
        except Exception as exc:  # optional: scripted companion only
            log.warning("local chat model unavailable (%s: %s)", type(exc).__name__, exc)

    def candidates(self, messages: list[dict], n: int = CANDIDATES) -> list[str]:
        """n sampled replies in one batched call (about as fast as one)."""
        torch = self._torch
        ids = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                                 return_dict=True)
        ids = {k: v.to(self.device) for k, v in ids.items()}
        with self._lock, torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=MAX_NEW_TOKENS, do_sample=True, temperature=0.7,
                                      top_p=0.9, repetition_penalty=1.1, num_return_sequences=n,
                                      pad_token_id=self.tokenizer.eos_token_id, max_time=GEN_SECONDS)
        start = ids["input_ids"].shape[1]
        replies = []
        for row in out:
            text = trim(self.tokenizer.decode(row[start:], skip_special_tokens=True))
            finished = bool((row[start:] == self.tokenizer.eos_token_id).any())
            if not finished and text[-1:] not in tuple(".?!)\"'"):
                text = ""  # cut off mid-sentence by the time or length limit ("Sorry to hear"): never shown
            replies.append(text)
        return replies

    def reply(self, history: list[dict], note: str = "") -> str:
        return best_of(self.candidates(build_messages(history, note)))


_shared: LocalChatModel | None = None
_shared_lock = threading.Lock()


def shared_chat_model() -> LocalChatModel:
    """Loaded once per process (1.5B weights)."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = LocalChatModel()
        return _shared
