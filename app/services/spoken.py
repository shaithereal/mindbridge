"""Translated Hindi and Tamil as people type them in English letters. For training data only: the app's replies do not use it.

The translator writes book language ("Enadhu iravu thookkam podhumana alavu illai"). People keep the English words and speak the rest
("en night thookam podhala"). Two steps: common book words are swapped for spoken or English ones, then a line is kept only when nearly
every word is one that people really typed (vocabulary, from the real chat and comment sets). The rest is dropped, not taught.
The word lists were not checked by a native speaker.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable

from app.services.romanise import romanise

COMMON = 5  # times a word must be seen in real lines to count as typed by people
KEEP = 0.85  # share of a line's words that must be
LONG = 11  # letters; an untyped word this long is book language on its own


def _pairs(text: str) -> dict[str, str]:
    return dict(pair.strip().split("=") for pair in text.replace("\n", ";").split(";") if pair.strip())


TAMIL = _pairs("""
enadhu=en;ennudaiya=en;ungaludaiya=unga;avargal=avanga;avargaludaiya=avanga;ennal=ennala;ungalal=ungalala;iruvarum=rendu perum
iravu=night;iravula=night la;indriravu=inniki night;iravil=night la;kaalai=kaalaila;maalai=evening;maalaila=evening la;nalliravula=midnight la
thookka=thookam;thookkam=thookam;thookkathai=thookam;thookkathula=thookathula;thookkaminmai=thookam illama;thookkathirku=thookathuku
unaruren=feel panren;unargiradhu=feel aagudhu;unarndhen=feel pannen;unarndhadhu=feel aachu;unarungal=feel pannunga
ivvalavu=ivlo;evvalavu=evlo;avvalavu=avlo;adhigamana=neraya;adhiga=neraya;kuraiva=kammi ah;kuraivana=kammiyana;kuraindha=kammi;sila=konjam
amaidhiyana=calm ana;amaidhiya=calm ah;amaidhiyai=amaidhi;udhavunga=help pannunga;udhava=help panna;udhavi=help;pazhaiya=pazhaya;pudhiya=pudhu
padukkaiku=bed ku;padukkai=bed;padukkaila=bed la;padukkaiyil=bed la;sirandha=best;nimidangal=minutes;nimidam=minutes;nimida=minutes
nimidangaluku=minutes ku;nimidangala=minutes ah;nimidathirku=minutes ku;viraivula=seekiram;viraiva=seekirama;shipt=shift;kadandha=pona;sendra=pona;aiya=sir
thodarndhu=continue ah;kanamagavum=heavy ah;kanamana=heavy ana;thayavuseydhu=please;nerathirku=time ku;nerathai=time;nerangalai=time;nerangal=hours;nerathil=time la
seydhu=panni;seydhen=pannen;seydhar=pannaru;seyya=panna;seyyalam=pannalam;seyyuma=pannuma;seyven=pannuven;seyvadhu=pandradhu;seydhal=panna;seyyum=pannum
nanbargal=friends;nanbar=friend;nanbarai=friend ah;nanban=friend;nanbanudan=friend kooda;kuraippadhu=kuraikradhu;suzhalgiradhu=suthudhu
unavu=saapadu;unavin=saapadu;unavai=saapadu;unavuku=saapadu ku;unavirku=saapadu ku;muzhuvadhum=full ah;veliye=veliya;alladhu=illana;meendum=thirumba
payanathai=travel;payanam=travel;motham=total ah;munbu=munnadi;munn=munnadi;thevaippadudhu=thevai;paarthu=paathu;paarthen=paathen;paarkka=paaka;paarkkalam=paakalam
kuraikka=kuraika;edhenum=edhavadhu;unmaiyana=real ana;murai=thadava;thanimaiya=thaniya;vilakugal=lights;vilaku=light;alavai=alavu
aalosanai=advice;thirumana=kalyana;thirumanam=kalyanam;kaaranama=naala;ulle=ulla;sorvagavum=tired ah;sorvaga=tired ah;sorva=tired ah;illaiyenula=illana
nesikum=love panra;anaivaraiyum=ellaraiyum;anaivarum=ellarum;ellorum=ellarum;anaithaiyum=ellathayum;ellavatraiyum=ellathayum;mudhalali=boss;kadumaiyanavar=strict
thittamittabadi=plan padi;purappadudhu=kelambudhu;purappadum=kelambum;vizhithukkolla=ezhundhirika;muyarchi=try;vegamana=fast ana;nadaippayanam=walk;nadaibayirchi=walking
udarpayirchi=exercise;salippa=bore ah;pazhakkathai=habit ah;pazhakkam=habit;vilai=price;kudippadhu=kudikradhu;kudithal=kudicha;kudithen=kudichen;kudikka=kudika
thondharavu=disturb;vaazhnal=vaazhkai;vaazhkkai=vaazhkai;vaazhkkaila=vaazhkaila;vaazhkkaiyai=vaazhkaiya;poyvittadhu=poiduchu;vazhiyillai=vazhi illa;mattume=mattum dhaan
moolai=brain;magizhchiya=happy ah;magizhchi=sandhosham;vishayangalai=vishayatha;vishayangal=vishayam;kaar=car;kozhi=chicken;marakka=maraka;kirin=green
mukkiyamana=important ana;thoonginal=thoongina;thoongivittu=thoongitu;edhirbarkuren=expect panren;thervu=exam;thervuku=exam ku;saay=chai;irundhadhal=irundhadhala
kidaithadhu=kedachudhu;kidaikum=kedaikum;kidaikuma=kedaikuma;kidaithal=kedacha;kuzhandhai=kozhandhai;kuzhandhaiyin=kozhandhai;kuzhandhaigal=pasanga;illamal=illama
madhu=drinks;periyavargal=periyavanga;nichayama=kandipa;valiyai=vali;virumburen=aasa padren;virumbala=pudikala;mudindhadhu=mudinjiduchu;erkanave=already
pirachanai=problem;pirachanaigal=problems;kandubidikka=kandupidika;veettai=veeta;veettilirundhu=veetla irundhu;veettirku=veetuku;manadhu=manasu
azhuthathudan=stress oda;azhutham=stress;koottam=meeting;aluvalaga=office;aluvalagam=office;aluvalagathula=office la;aluvalagathirku=office ku;panichumai=velai
udanadiya=udane;udanadi=udane;irakka=saaga;iranthuviduven=sethuduven;oyvai=rest;oyvu=rest;oyvedukka=rest eduka;kobam=kovam;kobama=kovama;oli=sound;samalithen=samalichen
elidhana=easy ana;elidhaga=easy ah;elidhil=easy ah;thenir=tea;theneer=tea;kaabi=coffee;kaabiyai=coffee;ka=cup;koppai=cup;koppaigal=cups;kap=cup;maruthuvar=doctor
arugilulla=pakkathula irukra;vaarandhira=weekly;vaara=week;vazhakkamana=usual ana;padhivugal=records;endral=na;endralum=naalum;pol=maadhiri;pola=maadhiri;pondra=maadhiri;podhu=appo
matrum=apram;veru=vera;illai=illa;kavalaiya=kavalaya;bayama=bayama;miga=romba;mudhal=first;palli=school;pallikku=school ku;kalloori=college;perundhu=bus;vimanam=flight
udal=body;ezhuppudhu=ezhuppudhu;kooruranga=solranga;thirumbi=thirumba;ninaikuren=nenaikren;ninaithen=nenachen;ninaippu=nenappu;virumbinen=aasa patten;pudhidha=pudhusa
sambalam=salary;panam=panam;kadan=loan;sandaiyai=sanda;sandai=sanda;thanniya=thaniya;thunai=thunai;vaguppu=class;vaguppuku=class ku;padam=padam;thiraippadam=padam;udhavudhu=help aagudhu
mudindhal=mudinja;irundhal=irundha;vandhal=vandha;kettal=keta;saapittal=saapta;saapitten=saapten;seidhen=pannen;thirudha=thiruda;arugil=pakkathula;neengal=neenga;mudindhuvida=mudinjida
nirutha=nirutha;niruthuvadhu=niruthradhu;kudumbam=family;kudumbathai=family ah;kudumbathinar=family;kudumbathudan=family oda;magan=paiyan;magal=ponnu;manaivi=wife;kanavar=husband
ezhundhen=ezhundhen;thoonginen=thoonginen;kettadha=kettadha;podhumana=podhumana;perumaippaduran=perumai padran;kashtappaduren=kashtapadren;kavalaippaduren=kavala padren
""")
HINDI = _pairs("""
paryapt=kaafi;samanya=normal;saptahik=weekly;pravritti=trend;graaf=graph;nikattam=sabse paas;steshan=station;tren=train;staind=stand;skool=school;kap=cup
bhojan=khana;dophar=dopahar;majboot=strong;keval=sirf;ve=woh;kathin=mushkil;prayas=koshish;sahayata=help;parivaar=family;parivar=family;karya=kaam;karyalay=office
atyadhik=bahut zyada;atyant=bahut;avashyakta=zaroorat;pareeksha=exam;pariksha=exam;vyayam=exercise;samay=time;mitra=dost;mitron=doston;chikitsak=doctor;kripya=please
swasthya=health;gambhir=serious;krodhit=gusse mein;vastav=asal;iccha=mann;anubhav=feel;chinta=tension;prashna=sawaal;uttar=jawaab;adhik=zyada;lagatar=continue
tanav=stress;thakavat=thakaan;smaran=yaad;sahkarmi=colleague;bheetar=andar;kintu=lekin;parantu=lekin;evam=aur;tatha=aur;vyakti=insaan;bistar=bed;upyog=use;sheeghra=jaldi
shift=shift;bos=boss;baithak=meeting;vetan=salary;yatra=trip;vishram=rest;nirash=nirash;prasann=khush;kopi=coffee;ghanton=ghante;udaan=flight;udan=flight
""")
# Case endings the lists do not spell out, only on words people did not type that way.
_ENDINGS = [(re.compile(pattern), to) for pattern, to in (
    ("athirku$", "athuku"), ("irku$", "iku"), ("ilirundhu$", "la irundhu"), ("giradhu$", "udhu"), ("vittadhu$", "duchu"), ("vittal$", "ta"),
    ("vitten$", "ten"), ("argal$", "anga"), ("angalai$", "anga"), ("angal$", "am"), ("athai$", "atha"), ("aiyai$", "aiya"), ("aga$", "ah"), ("kkiren$", "kren"))]


def vocabulary(lines: Iterable[str]) -> set[str]:
    seen = Counter(word for line in lines for word in re.findall("[a-z]+", line.lower()))
    return {word for word, times in seen.items() if times >= COMMON}


def _say(word: str, swaps: dict[str, str], known: set[str]) -> str:
    if word in swaps:
        return swaps[word]
    if word in known:
        return word
    for pattern, to in _ENDINGS if swaps is TAMIL else ():
        if (said := pattern.sub(to, word)) != word and all(w in known for w in said.split()):
            return said
    return word


def spoken(text: str, language: str, known: set[str]) -> str:
    """One line in Hindi or Tamil script as people would type it, or "" when it still reads like a book."""
    if language == "ta":
        text = text.replace("ஏன்", "யேன்")  # why = yen; "en" is "my"
    swaps = {"hi": HINDI, "ta": TAMIL}[language]
    known = known | {w for said in swaps.values() for w in said.split()}
    line = re.sub("[a-z]+", lambda m: _say(m[0], swaps, known), romanise(text, language).lower()).strip(" .,")
    words = re.findall("[a-z]+", line)
    odd = [w for w in words if w not in known]
    return line if words and len(odd) <= (1 - KEEP) * len(words) and all(len(w) < LONG for w in odd) else ""
