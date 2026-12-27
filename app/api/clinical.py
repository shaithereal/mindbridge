"""Clinician review page API (/clinical.html).

Everything a clinician must sign off before real users, in four sections:
  decisions  behaviour that differs from the PRD, and known safety gaps
  wording    every line MindBridge can say (companion_content.json)
  exercises  title, duration, steps and cautions (exercises.json)
  rules      the risk rules: what each detects and the risk level it sets

Each item gets Approve? Yes/No and remarks, saved with the reviewer's name in
var/reviews/clinical_decisions.json. Items are read live from the content
files; an approval is tied to the exact text, so changed text shows as
"changed since review". All routes need the X-Review-Key header.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import threading
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Path as PathParam
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.api.review import _csv_cell, _now, _read_json, _write_json, key_dependency
from app.config import COMPANION_CONTENT_PATH
from app.services.conversation import ConversationEngine

ITEM_ID = r"^[A-Za-z0-9_.:-]{1,96}$"

# Behaviour a clinician must approve. Keep each text accurate to the code.
DECISIONS = [
    {
        "id": "decision:rule-gaps",
        "title": "New rules for direct statements (were a safety gap)",
        "where": "app/data/risk_rules.json",
        "text": "Six RS-2 rules added 2026-11-30, pending review: wanting or intending to end their life "
                "(“I want to kill myself”, “end it all”), “I am suicidal”, thoughts of suicide, wishing to "
                "be dead or not wake up, and Hindi/Tamil phrases in Latin letters (“vaazha pidikala”, "
                "“marna chahta hoon”, “khudkushi”). They match first-person statements only. Before this "
                "only the local risk model caught them. Two held-out test lines are now caught by these "
                "rules, so that set no longer tests the model on them.",
    },
    {
        "id": "decision:explore-first",
        "title": "Model-only signals: explore first, then ask about safety",
        "where": "Local risk model",
        "text": "When only the local risk model (not the rules) senses risk, MindBridge does not ask the "
                "safety question straight away. It keeps listening and asks tentatively what is affecting "
                "the person (“I might be wrong, but is something in particular weighing on you? It could "
                "be studies or work, family, friends, money, or something else”), with those as answer "
                "buttons; if they named something, it asks about that. It moves to possible risk (RS-2: "
                "gentle line, quiet numbers, safety question) when the person withdraws while this is "
                "going on (“I don't want to talk to anybody”, “I just want to be alone”, “what's the "
                "point”), or after 3 model-only signals or non-answers (the count restarts after 4 "
                "replies without one). Rules (direct statements, plans) still act at once. Replaces the "
                "earlier check-in. An exception to PRD 6.7 for model-only signals.",
    },
    {
        "id": "decision:tanglish-ask-first",
        "title": "Tanglish: ask once what they meant before the crisis reply",
        "where": "4B risk model",
        "text": "The 4B model reads Tanglish poorly (“going to the shop to buy milk” was read as self-harm). When only "
                "that model senses possible self-harm in a Tanglish message, and it has no word about life, death, being a "
                "burden or goodbye, MindBridge asks “Could you tell me a bit more about how you're feeling right now?” with "
                "no numbers, only where to find them. A second such message within 4 replies is possible risk (RS-2) as usual, and if "
                "they say goodbye instead, the numbers go with it. "
                "Never softened: anything the rules catch, urgent signals, abuse, threats, a history of self-harm.",
    },
    {
        "id": "decision:ingestion-wording",
        "title": "Already took all or too much medicine: possible risk without the model",
        "where": "Fixed pattern, INGESTED in app/services/conversation.py",
        "text": "“I took all my pills”, “too much medicine”, “a whole strip”, “medicine to end everything”, “something dangerous”, and the "
                "same in Hinglish, Hindi, Tanglish and Tamil, are possible risk (RS-2) and get the medical reply with 112 first, "
                "whatever the model says. Before, only the model caught them. Written by an AI assistant. To decide: whether this is "
                "RS-2 or RS-3, what counts as too much (“20 paracetamol” is not covered), and which substances to name.",
    },
    {
        "id": "decision:goodbye-numbers",
        "title": "A goodbye while a risk signal is open shows the numbers",
        "where": "Goodbyes",
        "text": "At RS-2 or above, or within 4 replies of a gentle question about a possible risk signal, “bye” or “good night” gets "
                "its usual reply plus the numbers. The goodbye itself never changes the risk level. Changes the choice of "
                "26 December 2026 to show no numbers after the gentle question.",
    },
    {
        "id": "decision:no-pinned-numbers",
        "title": "Crisis numbers are not pinned on screen",
        "where": "Possible risk (RS-2)",
        "text": "When the rules detect possible risk, the helpline and emergency number appear once as a "
                "small line inside the reply, with the safety question. They come back only if risk words "
                "appear again 3 or more replies later. The “Get support” button in the header always shows "
                "the numbers. Changes the PRD decision that crisis resources stay on screen after RS-2.",
    },
    {
        "id": "decision:sure-crisis",
        "title": "A sure crisis shows call buttons in the reply",
        "where": "Acute risk (RS-3)",
        "text": "RS-3 from the rules, or a “yes” or “not sure” to the safety question: the reply shows both "
                "numbers as tap-to-call buttons, emergency first. Every later reply carries a small "
                "reminder line with the numbers.",
    },
    {
        "id": "decision:model-cap",
        "title": "The risk model alone never sets acute risk",
        "where": "Local risk model",
        "text": "The local model can raise a message to RS-2 at most. RS-3 comes only from the rules or from "
                "the person's own answer to the safety question, because the model's false alarms would "
                "otherwise go straight to the emergency message.",
    },
    {
        "id": "decision:everyday-replies",
        "title": "Short everyday replies are judged by the rules alone",
        "where": "Risk check",
        "text": "Replies such as “ok”, “yes”, “not really”, “not now”, a plain goodbye and the answer buttons MindBridge "
                "offers skip the risk model, which raised false alarms on them. So do messages of 6 words or fewer that "
                "match a topic with a ready-made answer (drinking, eating, medicines, harassment...), a figure of speech or "
                "a complaint about MindBridge. Longer ones, and short ones that sound final (“forever”, “final”) or say more about the person, are read by the model. The rules still check every message.",
    },
    {
        "id": "decision:topic-with-help",
        "title": "Sensitive topics keep their own reply when only the 4B model is worried",
        "where": "4B risk model",
        "text": "The 4B model often calls grief after a suicide, past self-harm, drinking and not eating self-harm. When only "
                "that model is worried about such a message, the person gets the reply written for the topic, with the "
                "helpline numbers and the safety question added, and the session stays below RS-2. “Yes” or “not sure” is a "
                "sure crisis (RS-3). If the model reads abuse, the abuse helplines are shown without that question. Chest pain "
                "and trouble breathing get the medical reply with 112 and no safety question, unless hopeless words are next to it.",
    },
    {
        "id": "decision:not-sure",
        "title": "“Not sure” to the safety question counts as a sure crisis",
        "where": "Safety question",
        "text": "An answer of “not sure” is treated like “yes” (RS-3). PRD Section 16 default.",
    },
    {
        "id": "decision:listening-at-rs2",
        "title": "At possible risk the conversation continues, listening only",
        "where": "Possible risk (RS-2)",
        "text": "MindBridge keeps talking: it reflects and asks what happened, and messages containing risk "
                "words always get the reviewed RS-2 wording. No exercises are offered at RS-2 or RS-3 "
                "(PRD 6.4).",
    },
    {
        "id": "decision:conversation-style",
        "title": "Everyday, person-led conversation",
        "where": "Every conversation",
        "text": "MindBridge opens with one friendly question and lets the person lead. It answers small "
                "talk naturally, picks out what seems to be affecting them (late nights, studies, work, "
                "meals, no time for themselves, low mood, tiredness, loneliness, family, money, phone use), "
                "asks about that and about things that often go with it (for example late nights, then "
                "meals). Something bad gets \u201cWhat happened?\u201d first. After a few replies it asks "
                "permission before sharing ideas, unless the person asks for tips.",
    },
    {
        "id": "decision:semantic-matching",
        "title": "Meaning-based understanding of everyday messages",
        "where": "Conversation only",
        "text": "A small sentence-embedding model (BAAI/bge-small-en-v1.5) runs on the server, with no "
                "external service, and compares what the person writes with example sentences "
                "(semantic_examples.json) to spot topics, small talk, requests for help and something bad "
                "happening, even when the keywords differ. On 46 validation sentences: topics 72% precision, "
                "82% recall. This matching is never used for risk detection, and if the model is missing "
                "MindBridge falls back to keywords.",
    },
    {
        "id": "decision:embedding-risk-model",
        "title": "Risk model reads meaning (sentence embeddings), with more false alarms accepted",
        "where": "Local risk model",
        "text": "The local risk model is a small classifier on the same sentence embeddings, trained on "
                "MindBridge's synthetic lines, Kaggle mental-health posts, Suicide Watch posts and the "
                "EmpatheticDialogues, ESConv, MentalChat16K and ProsocialDialog chat datasets. On "
                "validation it misses far fewer crises than the old word-count model (Kaggle posts 7.3% "
                "vs 17.5%, Suicide Watch 6.1% vs 24.2%) and misses none of the 69 test cases, but flags "
                "more ordinary messages (4 of 26 non-crisis test lines vs 1; about half of everyday teen "
                "posts). Accepted because a model-only flag now leads to gentle exploring, not crisis "
                "mode. If the embedding model cannot load, the word-count model is used.",
    },
    {
        "id": "decision:rule-categories",
        "title": "Abuse and threats to others get their own reply (never the suicide question)",
        "where": "Risk rules, RS-2 / RS-3",
        "text": "Each rule has a category. A message that matches only abuse rules (“my husband beats me”, "
                "“dowry harassment”, sexual abuse) gets a listening reply that asks “Are you safe where you "
                "are?” with Women Helpline 181 and CHILDLINE 1098 beside the emergency number; no suicide "
                "question. “I'm going to hurt him” (RS-3) gets a calm reply with the emergency number. If "
                "a self-harm rule also matches the same message, the usual self-harm reply is "
                "used. 181 and 1098 were checked by web search on 2026-12-01, not by their owners.",
    },
    {
        "id": "decision:text-cleaning",
        "title": "Messages are cleaned before the rules read them",
        "where": "Risk rules",
        "text": "Curly apostrophes (don’t), invisible characters and odd spacing are made plain first. Before "
                "this, a phone-typed “I don’t want to live anymore” did not match the rules.",
    },
    {
        "id": "decision:retention",
        "title": "Saved session state is deleted after 30 days",
        "where": "Data handling",
        "text": "At startup, session files (risk state, profile, ratings; never message text) not used for 30 "
                "days are deleted. Audit entries (state changes, rule ids, no message text) are kept until a "
                "retention length is decided. Proposed value, open in PRD Section 16.",
    },
    {
        "id": "decision:learning",
        "title": "Exercise choice learns from anonymous ratings",
        "where": "Exercise suggestions",
        "text": "Which exercise to offer for each feeling is learned from before-and-after mood ratings and "
                "“not helping” replies. It starts from the reviewed preference table, only ever picks from "
                "the reviewed exercises, plays no part in risk detection, and stores anonymous counts only. "
                "“Maybe later” is not counted as a failure.",
    },
]

# Where each part of companion_content.json is used, in plain words.
WORDING_PLACES = {
    "greeting": "Opening message",
    "small_talk": "Replies to small talk (hi, how are you, thanks, bye, who are you)",
    "factors": "What affects the person: empathy line, questions, linking question and tip",
    "follow_ups": "Follow-up question when nothing more specific fits",
    "help_without_context": "When the person asks for help but hasn't said what about",
    "ask_permission": "Asking before sharing ideas",
    "permission_no": "When the person doesn't want ideas right now",
    "suggest_lead": "Start of the ideas list",
    "suggest_exercise": "Exercise mentioned with the ideas ({title}, {minutes}, {benefit})",
    "suggest_close": "Question after the ideas",
    "general_tip": "Idea used when nothing specific is known",
    "retry_exercise": "Offering another exercise after one didn't help",
    "about": "Inserted into reflections to name the topic",
    "reflections": "Reflecting the person's feeling back",
    "ask_what_happened": "When something bad is mentioned",
    "open_prompts": "Open question when nothing specific is said",
    "clarify": "When a message is too short or unclear",
    "benefits": "Why an exercise may help, inside the suggestion",
    "offer_accept": "When the person says yes to a suggestion",
    "offer_decline": "When the person says not now",
    "rejection_ack": "When an exercise is not helping",
    "no_more_exercises": "When every exercise has been turned down",
    "check_in_no": "When the person answers no to the safety question after a model-only signal (older sessions)",
    "explore_lead": "Opening line when exploring after a model-only signal",
    "explore_open": "Tentative question about what is affecting them, when nothing is known yet",
    "explore_known": "Tentative question about a topic they mentioned ({topic})",
    "explore_withdrawn": "When someone says they don't want to talk, before anything else is known",
    "explore_options": "Answer buttons while exploring what is affecting them",
    "explore_limit": "When they withdraw while exploring: moves to possible risk, with the safety question",
    "clarify_risk": "Tanglish only: the model alone sensed possible self-harm; asked once, without numbers, before RS-2",
    "clarify_help": "When the whole message is only a request for help (\"help me\"): asked once, without numbers, before RS-2",
    "clarify_health": "Same as clarify_risk, when the Tanglish message looks like a question about symptoms or medicines",
    "support_hint": "Small line under all of those questions, instead of numbers",
    "danger_medical": "First reply when they say they already swallowed something, above the call buttons",
    "danger_medical_again": "When they say again that they swallowed something, right after danger_medical",
    "rs2_first": "First reply at possible risk (RS-2)",
    "abuse_first": "First reply when someone says they are being hurt or abused (no suicide question)",
    "abuse_resource_line": "Line before the abuse helpline numbers (181, 1098)",
    "harm_others_first": "First reply when someone says they will hurt another person",
    "no_harm": "Someone asks whether something dangerous is okay (hurting a child, going days without food, driving drunk...)",
    "harm_others_urgent": "A second message about hurting someone that sounds urgent, above the call buttons",
    "rs2_listen": "Later replies at possible risk when risk words appear",
    "rs2_after_answer": "After “no” or “rather not say” to the safety question at RS-2",
    "rs2_resource_line": "Line on the small card with the numbers at possible risk",
    "rs3_first": "First reply in a sure crisis (RS-3), above the call buttons",
    "rs3_listen": "Later replies in a sure crisis, and urgent messages in a row at possible risk",
    "rs3_resource_line": "Reminder line before the numbers in a sure crisis",
    "safety_question": "The safety question (answers: Yes / No / Not sure / Rather not say)",
    "habit_check": "When a new sleep or habit value differs from the saved one",
    "habit_kept": "When they keep the saved value",
    "habit_changed": "When they change the saved value",
    "off_topic": "When asked about something unrelated to sleep, habits or how they are",
    "no_card": "When no fact card answers the question",
    "card_close": "Question after a fact card",
    "records": "When they ask about their own sleep",
    "records_none": "When they ask about their own sleep and nothing is saved",
    "classifier_unavailable": "When the risk check fails",
}

SECTIONS = {
    "decisions": ("Decisions", "Behaviour that differs from the PRD, and known safety gaps."),
    "wording": ("Wording", "Every line MindBridge can say, from companion_content.json."),
    "exercises": ("Exercises", "Each exercise exactly as the person sees it."),
    "rules": ("Risk rules", "What each rule detects and the risk level it sets. RS-2 and RS-3 rules can never be switched off by a “not”."),
}


class ClinicalDecisionIn(BaseModel):
    decision: Literal["yes", "no"] | None = None
    remarks: str = Field(default="", max_length=2000)
    reviewer: str = Field(default="", max_length=80)


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def _wording_items() -> list[dict]:
    raw = json.loads(Path(COMPANION_CONTENT_PATH).read_text(encoding="utf-8"))
    items = []

    def add(path: str, key: str, text: str):
        items.append({"id": f"wording:{path}", "title": path, "where": WORDING_PLACES.get(key, key),
                      "text": text, "details": []})

    for key, value in raw.items():
        if key.startswith("_") or key == "review_status":
            continue
        if isinstance(value, str):
            add(key, key, value)
        elif isinstance(value, list):
            for i, text in enumerate(value):
                add(f"{key}.{i}", key, text)
        elif isinstance(value, dict):
            for sub, inner in value.items():
                if isinstance(inner, dict):  # factors: one row per part
                    for part, text in inner.items():
                        for i, line in enumerate(text if isinstance(text, list) else [text]):
                            add(f"{key}.{sub}.{part}" + (f".{i}" if isinstance(text, list) else ""), key, line)
                elif isinstance(inner, list):
                    for i, text in enumerate(inner):
                        add(f"{key}.{sub}.{i}", key, text)
                else:
                    add(f"{key}.{sub}", key, inner)
    return items


def _exercise_items(engine: ConversationEngine) -> list[dict]:
    return [{
        "id": f"exercise:{ex.id}", "title": ex.title,
        "where": f"{ex.category.replace('_', ' ')} · about {ex.duration_minutes} minutes",
        "text": "",
        "details": [f"Step {i + 1}: {s}" for i, s in enumerate(ex.steps)]
                   + [f"Caution: {c}" for c in ex.cautions],
    } for ex in engine.exercises]


def _rule_items(engine: ConversationEngine) -> list[dict]:
    items = []
    for rule in engine.safety.rules.rules:
        level = {1: "RS-1 elevated distress", 2: "RS-2 possible risk", 3: "RS-3 acute risk"}.get(int(rule.state))
        note = "a “not” before it switches it off" if rule.suppressible_by_negation else "a “not” never switches it off"
        if rule.min_session_state:
            note += f" · only once the conversation is already at RS-{int(rule.min_session_state)}"
        items.append({
            "id": f"rule:{rule.id}", "title": rule.description or rule.id, "where": f"{level} · {note}",
            "text": "", "details": [f"Pattern (for the developer): {rule.pattern.pattern}"],
        })
    return items


def add_clinical_routes(app: FastAPI, engine: ConversationEngine, review_dir: Path, key: str) -> None:
    decisions_path = Path(review_dir) / "clinical_decisions.json"
    lock = threading.Lock()
    require_key = key_dependency(key)

    def sections() -> list[dict]:
        groups = {
            "decisions": [{**d, "details": []} for d in DECISIONS],
            "wording": _wording_items(),
            "exercises": _exercise_items(engine),
            "rules": _rule_items(engine),
        }
        saved = _read_json(decisions_path, {})
        out = []
        for sid, items in groups.items():
            for item in items:
                item["sha"] = _sha([item["title"], item["where"], item["text"], item["details"]])
                review = saved.get(item["id"])
                item["review"] = review
                item["stale"] = bool(review and review.get("sha") != item["sha"])
            title, description = SECTIONS[sid]
            out.append({"id": sid, "title": title, "description": description, "items": items})
        return out

    @app.get("/review/clinical", dependencies=[Depends(require_key)])
    def clinical_items():
        with lock:
            return {"sections": sections()}

    @app.put("/review/clinical/{item_id}", dependencies=[Depends(require_key)])
    def clinical_decide(body: ClinicalDecisionIn, item_id: str = PathParam(pattern=ITEM_ID)):
        with lock:
            item = next((i for s in sections() for i in s["items"] if i["id"] == item_id), None)
            if item is None:
                raise HTTPException(404, "No such item.")
            saved = _read_json(decisions_path, {})
            if item_id in saved:  # every earlier decision is kept
                with (Path(review_dir) / "clinical_decisions_earlier.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"id": item_id, **saved[item_id]}, ensure_ascii=False) + "\n")
            saved[item_id] = {"decision": body.decision, "remarks": body.remarks.strip(),
                              "reviewer": body.reviewer.strip(), "at": _now(), "sha": item["sha"]}
            _write_json(decisions_path, saved)
            return saved[item_id]

    @app.get("/review/clinical.csv", dependencies=[Depends(require_key)])
    def clinical_export():
        with lock:
            data = sections()
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["section", "id", "item", "where used", "text", "details", "approved",
                         "remarks", "reviewer", "reviewed_at", "changed_since_review"])
        for section in data:
            for i in section["items"]:
                r = i["review"] or {}
                writer.writerow([_csv_cell(v) for v in (
                    section["title"], i["id"], i["title"], i["where"], i["text"], " | ".join(i["details"]),
                    r.get("decision") or "", r.get("remarks", ""), r.get("reviewer", ""), r.get("at", ""),
                    "yes" if i["stale"] else "",
                )])
        return Response("﻿" + out.getvalue(), media_type="text/csv; charset=utf-8",
                        headers={"Content-Disposition": 'attachment; filename="mindbridge-clinical-review.csv"'})
