# Replies in the letters the person typed

2026-12-26. Status: built. **No native speaker has checked any of the output.**

Someone who types Hinglish or Tanglish in English letters used to get Hindi or Tamil script back. Everyday replies now come in
English letters when the message was in English letters, and in native script when it was in native script.

## Options compared

40 everyday replies from `companion_content.json`, translated with the installed IndicTrans2 model. Read by the AI assistant that built this.

| Option | Result | New download |
|---|---|---|
| **(a) Translate, then respell with rules and word lists. Chosen** | Hindi reads like normal Hinglish spelling. Tamil is readable but bookish | None |
| (b1) IndicXlit (`ai4bharat-transliteration` 1.1.3, MIT) | Not run. Needs `fairseq` 0.12.2, whose last release is from 2022 and has no Python 3.12 build, plus about 12 more packages and the model (about 11 million parameters; about 130 MB according to a third-party repository) | Yes |
| (b2) `indic-transliteration` 2.7.6 (MIT, 1.2 MB), `uroman` 1.3.1.1 (Apache, 0.9 MB), `anyascii` 0.3.3 (ISC, 0.35 MB), `aksharamukha` 2.3 (AGPL), PyICU 2.17 (MIT, source only) | Not run. General letter-by-letter converters: they do not aim at chat spelling, so the same rules would still be needed | Yes |
| (c) Ask the 4B model to respell | Tried on 9 replies in each language. Hindi mostly good, but 1 of 9 came back in English. Tamil unusable: garbled words, English, or unchanged script. 1.3 to 2.1 s more per reply | None |

Option (c) also has a safety problem: the model can change the meaning after every check has passed. "Is the tiredness in your body or in
your head?" lost its meaning in Tamil. Rules cannot do that in the same way: the same word always gives the same spelling.

### Real output

| English | (a) rules | (c) 4B model |
|---|---|---|
| Is the tiredness more in your body or in your head? | Kya thakan aapke sharir mein adhik hai ya aapke sir mein? | Kya thakan aapke sharir mein adhik hai ya aapke sir mein? |
| Ah, a slow day? What do you usually enjoy doing... | Aah, ek dheema din? Jab aapke paas kuch khali samay hota hai toh aap aamtaur par kya karne mein aanand lete hain? | Ah, ek dheema din? Jab aapke paas kuch khali samay hota hai toh aap aamtaur par kya karne mein anand lete hain? |
| I'm doing well, thanks for asking! ... how are you feeling today? | Naan nalla iruken, kettadhuku nandri! Innaiku neenga eppadi feel panringa? | Naan nandaga irukiren, kettadarku nandri! Indru neenga eppadi unarkeeri? |
| Is the tiredness more in your body or in your head? | Sorvu unga udalula iruka alladhu unga thalaila iruka? | soruva ungal udal illana allathu ungal thalaichil illana? |
| Work can take up so much of your energy. | Velai unga aatralin perumbagudhiyai eduthu kollalam. | veeli ungal aethralin perumakalai eduthukko kollaam. |

### Against real chat spelling

Share of the words that appear at least 3 times in the local Hinglish and Tanglish chat datasets. It says the spelling is one people
use, not that the sentence is natural.

| | 40 replies used while writing the rules | Other replies (rule errors seen here were fixed too) |
|---|---|---|
| Hindi | 92% | 93% after fixes |
| Tamil | 75% | 70% before, 71% after |

## How natural it is

- **Hindi: good spelling, slightly formal words** ("adhik", "samay", "keval"). That formality comes from the translator.
- **Tamil: understandable, not how a friend types.** Common words and verb endings are spoken Tamil ("neenga", "iruku", "romba", "panringa"),
  but the rest is written Tamil in English letters ("aatralin perumbagudhiyai"). The Tamil-script reply has the same stiffness today.
- The condition in the sleep companion design was "only if a transliteration test reads naturally". Hindi meets it in our reading. Tamil
  meets it only partly. It was built for both because a person who types Tanglish may not read Tamil script well, and
  "Show English" stays one tap away. If a Tamil speaker finds it worse than script, turn Tamil off in `_localise`.

## How it works

1. The English reply passes all existing checks, then is translated.
2. The existing translation checks (script, numbers, length, repeats) run on the native-script text.
3. `app/services/romanise.py` changes the letters. Hindi: silent "a" dropped, long vowels by position, a short word list. Tamil: written
   endings become spoken ones, consonants get their sound from their neighbours, a short word list (a few swap a written word for
   the everyday one, such as மருத்துவர் to "doctor").
4. If a letter has no rule, the person gets the native-script reply, as before.

Any native-script letter in a message means native script. A message in English letters means English letters. Numbers, emoji and tapped buttons
(their labels are English) keep the last choice. The choice is kept in memory only. Screen readers get `hi-Latn` or `ta-Latn`.

Crisis, medical and careful-topic wording and helplines are not touched: they stay in English.

## Live examples, 2026-12-26

Running app, 4B model and translator, one chat per language.

| Typed | Reply |
|---|---|
| kal raat 1 baje soya aur 7 baje utha | Yeh vaastav mein thaka dene wala lagta hai, subah 1 baje tak jagne se aapko poori tarah se thaka diya hoga. Kuch ghanton tak aaram karne ke baad ab aap kaisa mehsoos kar rahe hain? |
| आज मन थोड़ा उदास है | मुझे खेद है कि आप आज उदास महसूस कर रहे हैं। ... (Hindi script) |
| innaiku office la romba velai, tired ah iruku | Velaila oru neenda naaluku apram idhu romba sorva iruku. Idhellam eppadi kadandhu vandhinga? |
| இன்னைக்கு கொஞ்சம் சோர்வா இருக்கு | மன்னிக்கவும், இன்று நீங்கள் சற்று சோர்வாக உணர்கிறீர்கள். ... (Tamil script) |
| neend ki goli kitni leni chahiye? / thookam varradhuku enna maathirai podalam | English, unchanged |

The first Hinglish message was answered in English: the 4B model was still loading, so the language was not recognised. That is the
existing fallback. "coffee kudicha thookam varadha?" was answered about alcohol; the English reply was already wrong, before translation.

## Translation mistakes found while reading

These are in the translator, not the respelling, and people already see them in native script. The current checks cannot catch them.

| English | What the translation says |
|---|---|
| What happened to you is not okay. | Tamil: what happened to you **is okay** (பரவாயில்லை) |
| ...or making yourself sick is really hard on your body | Hindi: **not** making yourself sick is hard on your body |
| What would you like me to know? | Hindi: what would **you** like to know? |
| It took a lot to tell me this. | Hindi and Tamil: it took **me** a long time to tell this |

The first, second and fourth belong to careful topics, which are normally shown in English. Lines like them should have fixed, human-checked translations.

## For a native speaker

[english-letter-samples.csv](../../review/english-letter-samples.csv): 40 replies in each language, with columns to fill in.
