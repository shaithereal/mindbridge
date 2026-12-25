"""Native-speaker review sheet for the drafted emotion lines (training_data/emotion/draft_lines.txt).

    python -m app.services.emotion_review                               # check the lines, write the sheet
    python -m app.services.emotion_review import filled1.xlsx filled2.xlsx

The import writes training_data/emotion/reviewed_lines.json: only lines a native speaker passed or corrected.
Train on that file, not on the drafts.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font

from app.config import BASE_DIR, VAR_DIR
from app.services.regional_review import FONT, GREY, THIN, YELLOW, _list, _style_header

LINES = BASE_DIR / "training_data" / "emotion" / "draft_lines.txt"
OUT = VAR_DIR / "regional_review" / "emotion_lines_review.xlsx"
REVIEWED = BASE_DIR / "training_data" / "emotion" / "reviewed_lines.json"
LANGS = {"tanglish": "Tanglish", "hinglish": "Hinglish"}
# The five emotions in app/services/emotion.py, plus neutral and positive.
EMOTIONS = {
    "hopelessness": "Believes nothing will get better or that trying is pointless. No thoughts of death or self-harm.",
    "overwhelm": "Too much at once; cannot keep up.",
    "anxiety": "Worried, nervous or scared about something, or uneasy for no reason.",
    "anger": "Angry, irritated or fed up with someone or something.",
    "sadness": "Sad, lonely, hurt, grieving or feeling worthless.",
    "neutral": "Plain facts or small talk with no clear feeling.",
    "positive": "Happy, relieved, calm, proud, grateful or excited.",
}
NEW_ROWS = 200


def load(path: Path = LINES) -> list[dict]:
    rows, lang, emotion, n = [], None, None, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            lang, emotion = line[3:].split()
            if lang not in LANGS or emotion not in EMOTIONS:
                raise ValueError(f"unknown heading: {line}")
            n = 0
        elif line.strip() and not line.startswith("#"):
            text, english = (part.strip() for part in line.split("|"))
            n += 1
            rows.append({"id": f"E-{lang[0].upper()}-{emotion[:4].upper()}-{n:02d}", "lang": lang,
                         "emotion": emotion, "text": text, "english": english})
    return rows


def problems(rows: list[dict], existing: list[str], rules) -> list[str]:
    """Repeats, near-copies of existing test lines, and lines the safety rules treat as possible risk."""
    out, tokens = [], lambda t: set(re.findall(r"[^\W_]+", t.lower()))
    known = [(t, tokens(t)) for t in existing]
    for row in rows:
        mine = tokens(row["text"])
        for other, theirs in known:
            if theirs and len(mine & theirs) / len(mine | theirs) >= 0.6:  # same limit as risk_training.clean
                out.append(f"{row['id']} too close to: {other}")
        if rules.evaluate(row["text"]).state >= 2:
            out.append(f"{row['id']} flagged by the safety rules: {row['text']}")
        known.append((row["text"], mine))
    return out


def _cells(ws, row: int, first: int, last: int, fill) -> None:
    for col in range(first, last + 1):
        c = ws.cell(row=row, column=col)
        c.fill, c.border, c.font = fill, THIN, Font(name=FONT, size=10)
        c.alignment = Alignment(wrap_text=True, vertical="top")


def build(rows: list[dict], out: Path = OUT) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "How to fill"
    ws.column_dimensions["A"].width, ws.column_dimensions["B"].width = 22, 100
    guide = [
        ("MindBridge: native-speaker check of emotion lines", ""),
        ("Why", "These Tanglish and Hinglish chat lines will teach MindBridge to notice how someone feels. An AI drafted "
                "them, so some will sound wrong. Your corrections decide which ones are used."),
        ("Please note", "Some lines are about sadness, grief or losing a baby. Skip any you like and stop whenever you need to. "
                        "Please do not add lines about suicide or self-harm. Tele-MANAS: 14416 (free, 24x7)."),
        ("Fill only yellow cells", ""),
        ("Tab: Check lines", "Use the language filter to see only yours. Natural? = would a real person text this? "
                             "Correct emotion? = is our label the main feeling? If not, pick Your emotion. If it sounds "
                             "wrong, write Your version. Choose Unsure when you are."),
        ("Tab: Write new lines", "Lines in your own words, spelled the way you text. These help the most."),
        ("Emotions", ""),
    ] + list(EMOTIONS.items())
    for r, (a, b) in enumerate(guide, 1):
        ws.cell(row=r, column=1, value=a).font = Font(name=FONT, bold=True, size=14 if r == 1 else 10)
        c = ws.cell(row=r, column=2, value=b)
        c.font, c.alignment = Font(name=FONT, size=10), Alignment(wrap_text=True, vertical="top")
    ws["A4"].fill = YELLOW

    ws = wb.create_sheet("Check lines")
    _style_header(ws, ["ID", "Language", "Text", "English meaning", "Our emotion", "Natural?", "Correct emotion?",
                       "Your emotion (if not correct)", "Your version (if not natural)", "Notes"],
                  [15, 12, 52, 45, 15, 11, 12, 18, 45, 30])
    # Mixed order, so the reviewer judges each line instead of agreeing with a block of the same label.
    rows = random.Random(0).sample(rows, len(rows))
    for i, row in enumerate(rows, 2):
        for col, v in enumerate((row["id"], LANGS[row["lang"]], row["text"], row["english"], row["emotion"]), 1):
            ws.cell(row=i, column=col, value=v)
        _cells(ws, i, 1, 5, GREY)
        _cells(ws, i, 6, 10, YELLOW)
    last = len(rows) + 1
    _list(ws, ["Yes", "No", "Unsure"], f"F2:G{last}")
    _list(ws, EMOTIONS, f"H2:H{last}")
    ws.auto_filter.ref = f"A1:J{last}"

    ws = wb.create_sheet("Write new lines")
    _style_header(ws, ["Language", "Emotion", "Your line", "English meaning (optional)", "Notes"], [14, 16, 60, 45, 30])
    for i in range(2, NEW_ROWS + 2):
        _cells(ws, i, 1, 5, YELLOW)
    _list(ws, LANGS.values(), f"A2:A{NEW_ROWS + 1}")
    _list(ws, EMOTIONS, f"B2:B{NEW_ROWS + 1}")

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def read_sheet(path: Path) -> tuple[dict[str, dict | None], list[dict], Counter]:
    """(line id -> passed line, or None if rejected; new lines; counts). Blank and Unsure lines are left out."""
    lang_of = {shown: lang for lang, shown in LANGS.items()}
    wb = load_workbook(path, data_only=True)
    checked, new, counts = {}, [], Counter()
    for row in wb["Check lines"].iter_rows(min_row=2, max_col=9, values_only=True):
        line_id, lang, text, _, emotion, natural, correct, own_emotion, own_text = (
            v.strip() if isinstance(v, str) else v for v in row)
        if not line_id:
            continue
        if natural not in ("Yes", "No") or correct not in ("Yes", "No"):
            counts["left out, not answered or unsure"] += 1
            continue
        text = text if natural == "Yes" else own_text
        emotion = emotion if correct == "Yes" else own_emotion
        if not text or emotion not in EMOTIONS:
            counts["rejected, no correction given"] += 1
            checked[line_id] = None
            continue
        counts["passed" if natural == correct == "Yes" else "corrected"] += 1
        checked[line_id] = {"id": line_id, "lang": lang_of[lang], "emotion": emotion, "text": text}
    for i, row in enumerate(wb["Write new lines"].iter_rows(min_row=2, max_col=3, values_only=True), 2):
        lang, emotion, text = (v.strip() if isinstance(v, str) else v for v in row)
        if not text:
            continue
        if lang not in lang_of or emotion not in EMOTIONS:
            counts["new, left out: language or emotion missing"] += 1
            continue
        counts["new"] += 1
        new.append({"id": f"{re.sub(r'[^A-Za-z0-9]+', '-', path.stem)}-{i}", "lang": lang_of[lang], "emotion": emotion, "text": str(text)})
    wb.close()
    return checked, new, counts


def merge(sheets: list[tuple[dict[str, dict | None], list[dict]]], existing: list[str], rules) -> tuple[list[dict], list[str]]:
    """Lines every reviewer who answered agrees on, plus new ones. Wording may differ: the first version is kept."""
    kept, dropped = [], []
    for line_id in sorted({i for checked, _ in sheets for i in checked}):
        answers = [checked[line_id] for checked, _ in sheets if line_id in checked]
        if None in answers or len({a["emotion"] for a in answers}) > 1:
            dropped.append(f"{line_id} rejected, or reviewers disagree")
        else:
            kept.append(answers[0])
    kept += [row for _, new in sheets for row in new]
    found = problems(kept, existing, rules)
    bad = {p.split(" ")[0] for p in found}
    return [r for r in kept if r["id"] not in bad], dropped + found


def import_sheets(paths: list[Path], existing: list[str], rules, out: Path = REVIEWED) -> int:
    sheets = []
    for path in paths:
        checked, new, counts = read_sheet(path)
        print(path.name, dict(counts))
        sheets.append((checked, new))
    rows, dropped = merge(sheets, existing, rules)
    print(*dropped, sep="\n")
    if not rows:
        print("nothing written: no line has been passed yet")
        return 1
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {out} ({len(rows)} lines)")
    return 0


def main() -> int:
    from app.core.risk import RulesLayer
    from app.services.hinglish_eval import load_cases
    from app.services.regional_review import test_rows

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("import").add_argument("sheets", type=Path, nargs="+")
    args = ap.parse_args()
    if args.cmd:
        return import_sheets(args.sheets, [c["text"] for c in load_cases() + test_rows()], RulesLayer.from_file())
    rows = load()
    print(Counter((r["lang"], r["emotion"]) for r in rows))
    found = problems(rows, [c["text"] for c in load_cases() + test_rows()], RulesLayer.from_file())
    if found:
        print("not written, fix these first:", *found, sep="\n  ")
        return 1
    if OUT.exists():  # may already hold a reviewer's answers
        print(f"not written, {OUT} already exists; move it first")
        return 1
    print(f"wrote {build(rows)} ({len(rows)} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
