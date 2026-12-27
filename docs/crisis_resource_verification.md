# Crisis resources: verification

Checked 28 December 2026 by an AI assistant through web search. **Level of proof: search results that quote official pages.** The government pages
(pib.gov.in, mha.gov.in) refused automated reading, and telemanas.mohfw.gov.in returned an empty page, so no official page except childlineindia.org
was read in full. **Nobody has called any number.** A named person must complete the checklist before real use. `last_verified` in `resources.json` was left unchanged.

| Number | Official source | Intended for | Hours | Availability | Caution |
|---|---|---|---|---|---|
| **14416** Tele-MANAS (also 1-800-891-4416) | Ministry of Health: [telemanas.mohfw.gov.in](https://telemanas.mohfw.gov.in), [PIB 2199421](https://pib.gov.in/PressReleasePage.aspx?PRID=2199421) | Anyone needing mental health support | 24/7, free | 20 languages, depending on the state | Not an ambulance or police service |
| **112** Emergency | Ministry of Home Affairs: [ERSS](https://www.mha.gov.in/en/commoncontent/emergency-response-support-system-erss) | Police, fire, medical | 24/7 | A 2023 parliamentary answer says all 36 states and union territories; a ministry page expected migration to finish by March 2026 | Completion not confirmed. Whether an ambulance is sent directly may vary by state; 108 is not in the app |
| **181** Women Helpline | Ministry of Women and Child Development: [PIB 2245904](https://pib.gov.in/PressReleasePage.aspx?PRID=2245904) | Women, emergency or not | 24/7, free | 35 states and union territories | **For women.** The app shows it to everyone who mentions abuse |
| **1098** Child helpline | Same ministry: [PIB 1942873](https://pib.gov.in/PressReleasePage.aspx?PRID=1942873), [notice on childlineindia.org](https://childlineindia.org/) | Children as defined in the Juvenile Justice Act (under 18), and adults worried about one | 24/7 | A December 2025 parliamentary answer says all 36 | **For children**, while the app is for adults. The notice says it is now run by districts and points to 112 for immediate support |

**Gap:** a man, or an adult who is not a woman, who reports abuse is shown 181 and 1098, which are not meant for him. 112 always comes too. Which number fits is in the approval register.

**Not confirmed:** the `languages` field in `resources.json` (English, Hindi, Tamil) for 112, 181 and 1098.

## Which reply uses which number

| Reply | Numbers, in order |
|---|---|
| `rs2_first`, `rs2_listen`, `rs2_help`, `rs2_method_refusal`, `medicine_ask` | 14416, 112 |
| `rs3_first`, `rs3_listen`, `danger_medical`, `medical_emergency`, `no_harm`, `harm_others_first`, `harm_others_urgent` | 112, 14416 |
| `rs2_first` when chest pain or breathing trouble is mentioned (new) | 112, 14416 |
| `abuse_first` | 181, 1098, 112 (all four when they also speak of ending their life) |
| Goodbye with an open signal (new) | 14416, 112; the abuse numbers in an abuse chat |
| `classifier_unavailable` (new) | 14416, 112 |
| `clarify_risk`, `clarify_help`, `clarify_health` | None, only "tap Get support" |
| "Get support" button | 112, 14416, always reachable |

## Translation gaps

All crisis, medical, abuse and helpline wording is English only. The only fixed Hindi and Tamil lines are the goodbyes (`talk_later`), written by an AI and unchecked.
`python -m app.services.language_review export --wording --out wording.csv` writes 60 lines for a translator.

## Checklist for the resource owner (repeat every 90 days)

- [ ] Open the official page for each number and save a dated copy
- [ ] Call each number from a mobile, in at least two states, at day and at night
- [ ] Ask Tele-MANAS and 1098 which languages are answered in your launch states
- [ ] Ask whether 112 sends an ambulance in each launch state, or whether 108 is needed
- [ ] Find a service for men and for other adults who report abuse
- [ ] Update `last_verified` and `verified_by` in `app/data/resources.json` with your own name
