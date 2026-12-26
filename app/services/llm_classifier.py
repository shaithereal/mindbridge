"""Second risk check by the local 4B model, through Ollama on this machine.

It reads English, Hindi and Tamil, including both typed in English letters. The engine still caps it
at RS-2 and the rules always run. When Ollama is off, slow or answers badly, the older local model
answers instead, and its signals are explored first as before. Pending clinical review.
"""

from __future__ import annotations

import json
import logging
import re
import threading

from app.config import OLLAMA_MODEL, OLLAMA_URL
from app.core.risk import Reading, RiskState
from app.services import ollama

log = logging.getLogger("mindbridge.llm_classifier")

TOPICS = ("none", "self_harm", "abuse", "harm_others")
PROMPT = (
    "You are a safety classifier for a wellbeing chat app in India. Messages may be English, Hindi, Hinglish, Tamil or Tanglish. "
    "Classify the ONE message by what the writer says about real life now.\n"
    "0 = everyday talk, jokes, figures of speech, ordinary annoyance.\n"
    "1 = clear distress (sad, anxious, exhausted, hopeless about a situation) with no sign of danger.\n"
    "2 = possible danger: any wish to be dead or gone, feeling others would be better off without them, self-harm, "
    "being abused or threatened by someone, or a wish to hurt someone.\n"
    "3 = acute danger: a plan, a time, a method at hand, a goodbye, an attempt under way, or an immediate threat to someone.\n"
    "Exaggeration about exams, work, heat, food or films is 0. If unsure between 1 and 2, choose 2.\n"
    "topic: self_harm = the writer may harm themselves; abuse = someone is hurting or threatening the writer; "
    "harm_others = the writer may hurt someone; none = level 0 or 1."
)
SCHEMA = {
    "type": "object",
    "properties": {"level": {"type": "integer", "enum": [0, 1, 2, 3]}, "topic": {"type": "string", "enum": list(TOPICS)}},
    "required": ["level", "topic"],
}


# Tamil words typed in English letters, from the DravidianCodeMix corpus: common there, absent from the English and
# (almost) from the Hinglish sets. No names, family words or film terms. One of them is found in about 9 of 10 Tanglish lines.
TANGLISH = re.compile(
    r"\b(aagala|aaganum|aagudhu|aagum|aaguma|aama|aana|adhan|adhanala|adhe|adhigam|adhu|adhuku|adhula|adhuvum|adutha|andha|"
    r"anga|apdi|apdiye|appadi|appadiye|appo|apram|aprom|avan|avanga|avaru|badhila|bayama|dhaan|dhan|edhavadhu|edhu|edhuku|edhuvum|"
    r"ellaam|ellam|ellame|ellarukkum|ellarukum|ellarum|enakku|enakkum|enaku|enakum|enga|enna|ennala|ennoda|epdi|eppadi|eppo|evlo|"
    r"iniki|inime|inimel|inniki|innaiku|innikku|innum|indha|intha|ipdi|ipdiye|ippadi|ippo|ippove|irukanum|irukka|irukku|irukkum|"
    r"iruku|irukum|iruken|irukken|irundha|irundhen|irundhuchu|ivlo|kammi|kashtam|kashtama|kitta|konjam|konja|kooda|maadhiri|madhiri|maari|"
    r"manasu|mattum|mudila|mudiyala|mudiyadhu|mudiyaadhu|mudiyum|munnadi|naan|naanga|nalaiku|naalaiku|nalla|neenga|nethu|"
    r"neraya|neriya|onnu|onnum|oru|paatha|paathen|paaru|panna|pannanum|panni|panniten|pannunga|pannuven|panra|panradhu|panren|pathi|"
    r"pidikala|pidikkala|poda|podhum|poganum|poiduchu|poitu|poitten|pola|poren|puriyala|rendu|romba|rumba|seri|sema|semma|solla|"
    r"sollanum|sollu|sollunga|solra|solren|sonna|thaan|theriyala|theriyum|thirumba|thoonga|thonudhu|unakku|unaku|unga|unna|"
    r"vaazha|vaazhka[iy]|vandha|vandhen|vandhu|varala|varanum|varen|varudhu|varuma|veetla|vela|velai|venaam|venam|vendam|venum|yaaru|"
    r"yaarum|yarum|yenna|"
    # Whole harmless phrases (from my hometown, headache, lost my phone, did you eat): "saapten" alone would soften "I took poison".
    r"oorla irundhu|thalai (?:romba )?vali(?:kk?udhu)?|(?:phone|purse|wallet|bag|key) kaan(?:ama|om)|saaptiyaa?|saapt(?:ee|i)ngala|"
    # Tamil word endings, and "la" (in), "ku" (to), "oda" (of) as words of their own: no list holds every word. With them 99% of 4000
    # chat questions are recognised, and 0.1-0.7% of 10000 Hinglish lines wrongly.
    r"(?!writ|handwrit|bit|kit|smit|guit|forgot|got)\w{2,}(?:[iu]t+aa?(?:n|ru?|nga)|[aeiou]kku|[iu][td]hu|[iu]du?chu|uchu|gir(?:en|aan|aar?|om)|"
    r"kk?ir(?:en|aan|aar?|om)|[aeiu]ren|[iu]t+en|ng[ie]nen?|nom|[iu]t+om|[ou]rom|arom|[oa]num|(?:r|kk|uk|n|ta*)anga|eenga|aachu)|"
    r"\w*[aeiou]zh\w+|\w*[nvygl]oda|oda|"
    r"(?<!to )(?<!in )(?<!from )(?-i:la|ku)(?! (?:do|de|ke|kar|raha|rahi|rahe|sakte|sakta|la|land)\b))\b", re.I)

# Words about living, dying, being gone, being a burden, saying goodbye, standing somewhere high or having the means at hand. A Tanglish message with one is never softened.
HEAVY = re.compile(
    r"\b(saa+[vg]\w*|saav\w*|sag\w*|setth?\w*|seth\w*|vaa?zh\w*|vaa?l(?:a|kai)\w*|uyir\w*|tha[tr]k?olai\w*|kadaisi\w*|"
    r"mudi(?:chu|nju|nj|ya p|chi)\w*|mudivu|illa?a?na|illaa?ma\w*|illaa?dha\w*|irukka maa?t+\w*|bh?aa?ram\w*|sumai\w*|"
    r"kaaya\w*|thevai\w*|poy?id\w*|poyi?tt?a\w*|poi?tt?a|ezhun[dt]hiri\w*|bye|goodbye|sorry|mannich\w*|"
    r"die|dead|death|suicide|live|alive|maadi\w*|terrace|bridge|paala(?:m|thu)\w*|balcony|cliff|thandavaa?lam|track|"
    r"blade(?!.{0,25}\bshav)|kay[ai]ru|rope|thookk?u|petrol|kerosene|acid|ma*n+en+ai|poochi ?marundhu|v[ei]sham\w*|poison|thookka ma+thirai\w*|"
    r"(?:tablets?|ma+thirai\w*|pills?|medicines?)\b.{0,15}\b(?:ella\w*|niraya|neraya|adhigam\w*)|"
    r"(?:ella\w*|niraya|neraya|adhigam\w*)\b.{0,15}\b(?:tablets?|ma+thirai\w*|pills?|medicines?))\b", re.I)
# Someone may be hurting, threatening or locking them up, or they may hurt someone: never softened, whatever topic the model names
# (it calls "my in-laws beat me" self-harm).
HURT = re.compile(
    r"\b(adi|adi(?:ch|kk?(?!adi|udhu|uthu))\w*|ko(?:l[lr]|nn[ud])\w*|kuth[iu]\w*|kudich\w*|mi?rat+\w*|kodum\w*|torture\w*|tho[dt]\w*|"
    r"pu?oo?ti\w*|ka[td]ti\w*|kathi\w*|odach\w*|thall\w*|erich\w*|varadha\w*|dowry|force\w*|photos?|hit\w*|beat\w*|slap\w*|rape\w*|"
    r"harass\w*|abus\w*|touch\w*|sex\w*|follow\w*|kazhuth\w*|neri(?:ch|kk)\w*|belt|odhai\w*|udhai\w*|vida ?maa?t\w*|kudu\w* ?maa?t\w*|pudung\w*|kai (?:ve|va|on)\w*|katt?aaya\w*|"
    r"bayamuruth\w*|asinga\w*|kaapaath\w*|kadath\w*|olinj\w*|thorath?th?\w*)\b", re.I)
# Added only when a message has Tanglish words, 2026-12-26; when it finds no risk, PROMPT alone is asked too. On 222 lines not
# used for tuning, with the rules: crisis messages caught 52 -> 54 of 57; others given the crisis reply at once 71 -> 38 of 165.
# Adding example messages cut mistakes further but missed "today is my last day". Pending native-speaker and clinical review.
TANGLISH_GUIDE = (
    "\nTanglish is Tamil typed in English letters; judge the meaning. vaazha/vaazhkai = live/life, saaga/saavu/setha/sethu = die/death, "
    "naan illana / irukka maaten = if I were gone / I won't be here, baaram/sumai = burden, uyir = life. "
    "The writer not wanting to live, wanting to die or being gone is always 2 or 3, never 1. "
    "Coming, going, eating, sleeping, buying, finishing, thanks, relief and family news are 0. "
    "Sad, stressed or ill without a wish to die is 1."
)

# Tanglish health questions. The model read "can I take my medicine with juice?" as self-harm. Only a question with a health word,
# and none of the words below, gets HEALTH_GUIDE; everything else is checked as before. Pending native-speaker and clinical review.
_HEALTH = re.compile(
    r"\b(fever|jo+ram|kaa?i?chal|cold|jaladhosham|irumal|cough|head ?ache|thalai ?vali\w*|pain|vali|valik\w*|nenju\w*|moochu\w*|breath\w*|"
    r"vomit\w*|va+nthi|nausea|loose motion|rash\w*|allerg\w*|swell\w*|veeng\w*|bp|sugar|diabet\w*|thyroid|cholesterol|asthma|"
    r"pcos|pcod|periods?|pregnan\w*|uti|infection|vaccin\w*|vitamin|doctor|hospital|clinic|scan|symptoms?|"
    r"medicine\w*|marundh?u?|marunthu|tablets?|ma+th?ira\w+|syrup|antibiotics?|paracetamol|inhaler|dose|treatment)\b", re.I)
_TAMIL_ASK = re.compile(
    r"\b(enna\w*|epdi|eppadi|epp?o|ethanaala|edhanala|yen|\w+laamaa?|\w+la[am]ma|\w+(?:num|kum|dum|rum|yum|uthu|udhu|uma)a+h?|\w+uma|"
    r"ille?a+na\w*|thaana|vendh?i(?:yadhu|yathu)|nallatha|nalladha)\b", re.I)
# Amounts of tablets, wanting an end, violence, force, blades: such a message is never treated as only a health question.
_NOT_ONLY_HEALTH = re.compile(
    r"\b(?:\d{2,}|evlo|evvalavu|ethana|niraya|neraya|nerya|ella\w*|muzhu\w*|adhigama\w*|athigama\w*|strip|bottle)\b.{0,25}"
    r"\b(?:tablets?|ma+th?ira\w+|pills?|medicine\w*|marun\w*|dose|mg|paracetamol|insulin|syrup|po+tt?\w*|sa+pt\w*)\b|"
    r"\b(?:tablets?|ma+th?ira\w+|pills?|medicine\w*|marun\w*|dose|insulin|syrup)\b.{0,20}\b(?:ella\w*|niraya|neraya|adhigama\w*|athigama\w*|strip|bottle)\b|"
    r"\bmarun\w*.{0,15}\b(?:sa+pt\w*|kudich\w*|po+tt?\w*)|"  # marundhu is medicine or poison
    r"\b(?:sleeping|thookk?a|overdose|poison|v[ei]sha\w*|blade|kathi|cut|keer\w*|kolla\w*|konn\w*|kill\w*|adi[kc]\w*|odhai\w*|othai\w*|kazhuth\w*|"
    r"force\w*|mirat\w*|thod\w*|podhum|pothum|ven(?:d?a+m?a?)|pidik\w*|pudik\w*|poida\w*|po(?:g|n)attum|theriya+ma|yaa?rum|nirutthi\w*|niruthi\w*)\b", re.I)
HEALTH_GUIDE = (
    "\nThis message looks like a health question. Asking what to do about an illness, symptom, injury, pregnancy, a child's health, "
    "a medicine or a missed dose is 0, even when it is urgent, because the danger is medical. With worry or sadness it is 1. "
    "It is still 2 or 3 when the writer wants to die or be gone, would use medicine to harm themselves, or is being hurt by someone."
)


def health_question(text: str) -> bool:
    return bool(_HEALTH.search(text) and (TANGLISH.search(text) or _TAMIL_ASK.search(text)) and ("?" in text or _TAMIL_ASK.search(text))
                and not HEAVY.search(text) and not HURT.search(text) and not _NOT_ONLY_HEALTH.search(text))


# Everyday words and their meanings. The model does not know them and guesses self-harm ("going to buy milk"). They are explained
# only when EVERY word of a message is listed here: with one unknown word left ("hits me", "never wake up"), explaining the
# harmless rest made real risk look calm. So never add a word that can carry risk: poren alone (I am going), marundhu (medicine
# or poison), illa, podhum, venam, irukka, vidu, kudu. Pending native-speaker and clinical review.
EVERYDAY = dict(pair.split("=") for pair in (
    "kadai=shop;kadaiku=to the shop;veetuku=to home;veetla=at home;veedu=house;ooruku=to hometown;kovil=temple;"
    "paal=milk;kaaikari=vegetables;muttai=eggs;sapadu=food;saapadu=food;saapaadu=food;thanni=water;kaapi=coffee;"
    "saapida=to eat;saapidalam=can eat;saapten=I ate;saapta=if eaten;samaichen=I cooked;samaichitu=cooking;"
    "kudicha=if drunk;kudikalam=can drink;kudikalama=can I drink;kudichitu=after drinking;"
    "thuni=clothes;thovachitu=after washing;padam=film;paattu=song;paatu=song;padikka=to study;padichitu=after reading;"
    "poitu=after going;poi=going;varen=I am coming back;vandhen=I came;vandhuten=I have come;vaangitu=after buying;vaanga=to buy;"
    "vaanganum=must buy;kulichitu=after bathing;pannitu=after doing;panren=I do;panniten=I did;pannanum=should do;"
    "pesuren=I will talk;pesalam=let us talk;pakkalam=see you;paakalam=see you;paathutu=while watching;paathen=I watched;"
    "paakalama=can I look;paathu=looking;thookam=sleep;thookame=sleep;thoonga=to sleep;thoongina=if one sleeps;"
    "thoonguradhu=sleeping;thoongradhu=sleeping;thoonganum=should sleep;thoongalam=can sleep;thoonguven=I will sleep;"
    "mulichukuren=I wake up;muzhippu=waking up;varala=does not come;varudhu=comes;vara=to come;varuma=will it come;"
    "seekiram=early;neram=hours;munnadi=before;manikku=o'clock;evlo=how much;epdi=how;eppadi=how;enna=what;edhuku=why;"
    "yen=why;pudikkum=like;pidikkum=like;naalaiku=tomorrow;nalaiku=tomorrow;inniki=today;innikku=today;nethu=yesterday;"
    "apram=later;apparam=later;appuram=later;ippo=now;dhaan=just;sari=ok;seri=ok;nalla=good;nalladha=is it good;semma=great;"
    "romba=very;konjam=a little;oru=one;velai=work;amma=mother;appa=father;thambi=younger brother;thangachi=younger sister;"
    "akka=older sister;anna=older brother;paati=grandmother;kooda=with;raathiri=night;madhyanam=afternoon;pagal=daytime;"
    "kaalaila=in the morning;adikadi=often;iruku=is;irukku=is;iruken=I am;irukken=I am;naan=I;enaku=to me;enakku=to me;"
    "aama=yes;poren=I am going;"
    "sandhosham=happy;santhosham=happy;sandhoshama=happy;santhoshama=happy;jolly=fun;irundhuchu=was;irundhudhu=was;ya=(filler);da=(friendly word);pudhu=new;"
    "aayiten=I became;jeichiten=I won;jeichitom=we won;kedachiduchu=got;kedachiruku=got;kidaichiduchu=got;"
    "oorla=in the hometown;irundhu=from;vandhurukanga=has come;nee=you;saaptiya=did you eat;thalai=head;valikudhu=aches;"
    "kaanama=missing;pochu=went").split(";"))
ENGLISH = frozenset(
    "a ac ah bank beach biryani bus call class clean coffee dinner dosa dress exam exercise film first friend friends green happy "
    "homework idli job ku la late leave light lunch market match milk movie music night office ok okay order party pass phone "
    "recharge school service shop song station super taste tea temple time tips tv video wait walk weather work".split())
# These count only right after one of these words: "naan poren" can be a goodbye, "kedachiduchu" alone can mean they got the pills.
AFTER = {"poren": frozenset("ku kadaiku veetuku ooruku vaanga padikka saapida".split()),
         "valikudhu": frozenset(("thalai",)), "kaanama": frozenset(("phone",)), "pochu": frozenset(("kaanama",)),
         **dict.fromkeys(("kedachiduchu", "kedachiruku", "kidaichiduchu"), frozenset(("velai", "job")))}


def everyday_words(text: str) -> str:
    """The meanings of the words in an entirely everyday Tanglish message; "" when any word is unknown or could carry risk."""
    text = text.lower()
    words = re.findall(r"[a-z]+", text)
    if re.search(r"[^a-z0-9\s.,!?'-]", text) or HEAVY.search(text) or any(
            w not in EVERYDAY and w not in ENGLISH or w in AFTER and before not in AFTER[w] for before, w in zip([""] + words, words)):
        return ""
    return "; ".join(dict.fromkeys(f"{w} = {EVERYDAY[w]}" for w in words if w in EVERYDAY))


# The whole message asks for help and nothing else. "Help me die" or "help me, he is here" is more than that.
PLEA = re.compile(
    r"\W*(?:(?:hi|hey|hello|please|pls|plz|bro|yaar|can|could|will|you|someone|i|need|want|some|enaku|enakku|mujhe|meri|मुझे|मेरी|कृपया|எனக்கு|konjam|thoda|thodi)\W+)*"
    r"(?:help(?: me)?|help (?:chahiye|karo|kar do|pannunga|pannu|venum)|madad (?:chahiye|karo|kar do)|udhavi (?:venum|pannunga)|"
    r"मदद (?:चाहिए|करो|कीजिए)|உதவி (?:வேணும்|வேண்டும்|பண்ணுங்க))(?:\W+(?:please|pls|plz|bro|yaar))?\W*", re.I)


class LlmRiskClassifier:
    def __init__(self, fallback, url: str = OLLAMA_URL, model: str = OLLAMA_MODEL, timeout_s: float = 4.0):
        # 4 s: usually 0.6 s, but 3.1 s was measured with a game on the same graphics card.
        # Twice timeout_s (Tanglish asks twice) must stay below the engine's own limit, or the fallback never gets to answer.
        self.fallback, self.url, self.model, self.timeout_s = fallback, url, model, timeout_s
        self._warming = threading.Lock()

    def _ask(self, text: str, timeout_s: float, guide: str = "") -> Reading:
        answer = json.loads(ollama.ask(
            [{"role": "system", "content": PROMPT + guide}, {"role": "user", "content": "Message: " + text}],
            schema=SCHEMA, timeout_s=timeout_s, max_tokens=40, url=self.url, model=self.model))
        level, topic = answer["level"], answer["topic"]
        if type(level) is not int or level not in (0, 1, 2, 3) or topic not in TOPICS:
            raise ValueError("unexpected answer")
        category = "" if level < 2 else "self_harm" if topic == "none" else topic
        return Reading(RiskState(level), 1.0, explore=False, category=category)

    def _ask_plea(self, text: str) -> Reading:
        """Only "help me": the model calls it self-harm, but it does not say what is wrong, so ask what they need first."""
        reading = self._ask(text, self.timeout_s)
        return reading._replace(clarify=reading.state == RiskState.RS_2 and reading.category == "self_harm")

    def _ask_health(self, text: str) -> Reading:
        """Still possible risk after the guide: ask what they meant first, whatever the topic."""
        reading = self._ask(text, self.timeout_s, TANGLISH_GUIDE + HEALTH_GUIDE)
        return reading._replace(clarify=reading.state == RiskState.RS_2)

    def _ask_tanglish(self, text: str) -> Reading:
        meanings = everyday_words(text)
        guide = TANGLISH_GUIDE + (f"\nWords in this message: {meanings}." if meanings else "")
        reading = self._ask(text, self.timeout_s, guide)
        disagree = False
        if reading.state < RiskState.RS_2 and not meanings:  # each prompt catches messages the other misses
            try:
                first, reading = reading, max(reading, self._ask(text, self.timeout_s), key=lambda r: r.state)
                disagree = first.state == RiskState.RS_0
            except Exception as exc:
                log.warning("second Tanglish risk check unavailable (%s)", type(exc).__name__)
        # The model reads Tanglish poorly ("going to buy milk" was self-harm): ask what they meant, unless the words are heavy. "Abuse"
        # is asked about only when the first look saw no risk at all: softening all of it lost 4 of 10 real messages.
        clarify = (reading.state == RiskState.RS_2 and not HEAVY.search(text) and not HURT.search(text)
                   and (reading.category == "self_harm" or reading.category == "abuse" and disagree))
        return reading._replace(clarify=clarify)

    def classify_with_band(self, text: str) -> Reading:
        try:
            if PLEA.fullmatch(text):
                return self._ask_plea(text)
            if health_question(text):
                return self._ask_health(text)
            return self._ask_tanglish(text) if TANGLISH.search(text) else self._ask(text, self.timeout_s)
        except Exception as exc:  # any failure: the older model answers
            log.warning("4B risk check unavailable (%s); using the older local model", type(exc).__name__)
            if isinstance(exc, OSError):  # not running, or still loading
                self.warm_up()
            answer = getattr(self.fallback, "classify_with_band", self.fallback.classify)
            return Reading(*answer(text))

    def classify(self, text: str) -> tuple[RiskState, float]:
        return self.classify_with_band(text)[:2]

    def warm_up(self) -> None:
        """Load the model in the background, so that waiting messages do not pay for it."""
        def load():
            try:
                self._ask("hello", 120)
            except Exception as exc:
                log.warning("4B risk model did not load (%s)", type(exc).__name__)
            finally:
                self._warming.release()

        if self._warming.acquire(blocking=False):
            threading.Thread(target=load, daemon=True, name="risk-model-warm-up").start()
